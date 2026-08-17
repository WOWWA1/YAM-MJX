"""ssik motion-planning adapter for TiPToP/YAM.

Replacement seam:

    MotionGen.plan_single(start_q, target_pose)
      -> ssik.solve(target_pose as link_6 pose)
      -> MotionGen.plan_single_js(start_q, q_goal)

cuRobo still does the actual trajectory planning and collision checking. ssik
only proposes exact YAM joint candidates for the requested end pose.
"""

from __future__ import annotations

import argparse
import math
from typing import Iterable

import numpy as np


# Matches the YAM cuRobo generated asset in generate_yam_curobo_assets.py.
# cuRobo's Pose.from_list default convention is [x, y, z, qw, qx, qy, qz].
GRASP_FRAME_FROM_LINK_6 = (
    0.0,
    -0.044,
    0.1065,
    0.0,
    0.0,
    -0.194643084110187,
    0.9808741355587244,
)


def _matrix_from_pos_quat_wxyz(values: Iterable[float]) -> np.ndarray:
    x, y, z, qw, qx, qy, qz = [float(v) for v in values]
    return _matrix_from_pos_quat(x, y, z, qw, qx, qy, qz)


def _matrix_from_pos_quat_xyzw(values: Iterable[float]) -> np.ndarray:
    x, y, z, qx, qy, qz, qw = [float(v) for v in values]
    return _matrix_from_pos_quat(x, y, z, qw, qx, qy, qz)


def _matrix_from_pos_quat(
    x: float,
    y: float,
    z: float,
    qw: float,
    qx: float,
    qy: float,
    qz: float,
) -> np.ndarray:
    norm = math.sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
    if norm == 0.0:
        raise ValueError("zero quaternion")
    qw, qx, qy, qz = (qw / norm, qx / norm, qy / norm, qz / norm)

    rot = np.array(
        [
            [
                1.0 - 2.0 * (qy * qy + qz * qz),
                2.0 * (qx * qy - qz * qw),
                2.0 * (qx * qz + qy * qw),
            ],
            [
                2.0 * (qx * qy + qz * qw),
                1.0 - 2.0 * (qx * qx + qz * qz),
                2.0 * (qy * qz - qx * qw),
            ],
            [
                2.0 * (qx * qz - qy * qw),
                2.0 * (qy * qz + qx * qw),
                1.0 - 2.0 * (qx * qx + qy * qy),
            ],
        ],
        dtype=np.float64,
    )
    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = rot
    mat[:3, 3] = [x, y, z]
    return mat


def parse_ssik_args(
    argv: list[str],
    *,
    default_skip_calls: int = 0,
) -> tuple[argparse.Namespace, list[str]]:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument(
        "--yam-ssik-mode",
        choices=("replace", "compare", "off"),
        default="replace",
        help=(
            "replace: use ssik q candidates then cuRobo joint-space planning; "
            "compare: log ssik candidates but keep original cuRobo pose planning; "
            "off: delegate directly to the original runner."
        ),
    )
    parser.add_argument(
        "--yam-ssik-transform",
        choices=("curobo-wxyz", "intended-xyzw", "identity", "all"),
        default="curobo-wxyz",
        help=(
            "How to convert TiPToP/cuRobo's configured EE target into ssik's "
            "base_link->link_6 target. 'curobo-wxyz' matches cuRobo's actual "
            "fixed_transform parser; 'intended-xyzw' checks the common xyzw "
            "interpretation; 'identity' treats the target as link_6 already."
        ),
    )
    parser.add_argument("--yam-ssik-max-solutions", type=int, default=8)
    parser.add_argument(
        "--yam-ssik-max-calls",
        type=int,
        default=0,
        help="Only intercept the first N plan_single calls. 0 means unlimited.",
    )
    parser.add_argument(
        "--yam-ssik-skip-calls",
        type=int,
        default=default_skip_calls,
        help=(
            "Delegate the first N plan_single calls to original cuRobo before "
            "intercepting. Useful for skipping cuRobo warmup calls."
        ),
    )
    parser.add_argument(
        "--yam-ssik-no-fallback",
        action="store_true",
        help="If ssik+joint-space planning fails, do not fall back to original cuRobo pose planning.",
    )
    parser.add_argument(
        "--yam-ssik-respect-limits",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Pass respect_limits to ssik.solve.",
    )
    return parser.parse_known_args(argv)


def _pose_to_matrix(goal_pose) -> np.ndarray:
    mat = goal_pose.get_matrix()
    if mat.ndim == 3:
        mat = mat[0]
    return mat.detach().cpu().numpy().astype(np.float64, copy=False)


def _pose_summary(mat: np.ndarray) -> dict[str, list[float]]:
    return {
        "xyz": [round(float(v), 6) for v in mat[:3, 3]],
        "x_axis": [round(float(v), 6) for v in mat[:3, 0]],
        "y_axis": [round(float(v), 6) for v in mat[:3, 1]],
        "z_axis": [round(float(v), 6) for v in mat[:3, 2]],
    }


def _wrap_delta(q_a: np.ndarray, q_b: np.ndarray) -> np.ndarray:
    return np.arctan2(np.sin(q_a - q_b), np.cos(q_a - q_b))


def _linf_to_seed(q: np.ndarray, q_seed: np.ndarray) -> float:
    return float(np.max(np.abs(_wrap_delta(q, q_seed))))


def _is_success(result) -> bool:
    try:
        import torch

        success = getattr(result, "success", False)
        if torch.is_tensor(success):
            return bool(success.detach().any().cpu().item())
    except Exception:
        pass
    return bool(getattr(result, "success", False))


def _plan_single_js_compat(motion_gen, start_state, goal_state, plan_args, plan_kwargs):
    """Call plan_single_js with only the args it supports.

    ``MotionGen.plan_single`` accepts pose-only extras such as ``link_poses``.
    ``MotionGen.plan_single_js`` intentionally does not, so the replacement path
    keeps only the shared plan_config argument.
    """
    if plan_args:
        return motion_gen.plan_single_js(start_state, goal_state, plan_args[0])

    js_kwargs = {}
    if "plan_config" in plan_kwargs:
        js_kwargs["plan_config"] = plan_kwargs["plan_config"]
    return motion_gen.plan_single_js(start_state, goal_state, **js_kwargs)


def _plan_single_js_with_config(motion_gen, start_state, goal_state, plan_config):
    if plan_config is None:
        return motion_gen.plan_single_js(start_state, goal_state)
    return motion_gen.plan_single_js(start_state, goal_state, plan_config)


def _transform_candidates(name: str) -> list[tuple[str, np.ndarray]]:
    candidates = [
        ("curobo-wxyz", _matrix_from_pos_quat_wxyz(GRASP_FRAME_FROM_LINK_6)),
        ("intended-xyzw", _matrix_from_pos_quat_xyzw(GRASP_FRAME_FROM_LINK_6)),
        ("identity", np.eye(4, dtype=np.float64)),
    ]
    if name == "all":
        return candidates
    return [(candidate_name, mat) for candidate_name, mat in candidates if candidate_name == name]


def _candidate_qs(
    *,
    yam_ik,
    world_from_goal_ee: np.ndarray,
    link_6_from_goal_ee: np.ndarray,
    q_seed: np.ndarray,
    max_solutions: int,
    respect_limits: bool,
) -> list[object]:
    world_from_link_6 = world_from_goal_ee @ np.linalg.inv(link_6_from_goal_ee)
    solutions = yam_ik.solve(
        world_from_link_6,
        q_seed=q_seed,
        max_solutions=max_solutions,
        respect_limits=respect_limits,
    )
    return sorted(solutions, key=lambda sol: _linf_to_seed(np.asarray(sol.q, dtype=np.float64), q_seed))


def plan_single_pose_with_ssik(
    *,
    motion_gen,
    start_state,
    goal_pose,
    plan_config,
    transform_name: str = "curobo-wxyz",
    max_solutions: int = 8,
    respect_limits: bool = True,
):
    """Try ssik IK candidates followed by cuRobo joint-space planning.

    Returns:
        ``(result, info)`` where result is the first successful
        ``MotionGen.plan_single_js`` result, or the last failed joint-space
        result if no candidate succeeds. ``info`` is JSON-friendly diagnostic
        data about ssik solutions and cuRobo joint-space attempts.
    """
    try:
        import ssik.prebuilt.yam_ik as yam_ik
    except ModuleNotFoundError as exc:
        if exc.name == "ssik":
            raise SystemExit(
                "ssik is not installed in this TiPToP Python environment. Install it with:\n"
                "  pixi run python -m pip install ssik"
            ) from exc
        raise

    import torch
    from curobo.types.state import JointState

    start_q = start_state.position.detach().cpu().reshape(-1).numpy().astype(np.float64)[:6]
    goal_mat = _pose_to_matrix(goal_pose)
    info = {
        "target": _pose_summary(goal_mat),
        "transform": transform_name,
        "attempts": [],
        "solutions_total": 0,
        "success": False,
    }

    last_result = None
    for candidate_name, link_6_from_goal_ee in _transform_candidates(transform_name):
        solutions = _candidate_qs(
            yam_ik=yam_ik,
            world_from_goal_ee=goal_mat,
            link_6_from_goal_ee=link_6_from_goal_ee,
            q_seed=start_q,
            max_solutions=max_solutions,
            respect_limits=respect_limits,
        )
        info["solutions_total"] += len(solutions)
        info["attempts"].append(
            {
                "transform": candidate_name,
                "solutions": len(solutions),
                "best_linf": None
                if not solutions
                else _linf_to_seed(np.asarray(solutions[0].q, dtype=np.float64), start_q),
                "joint_space": [],
            }
        )

        for solution in solutions:
            q_goal_np = np.asarray(solution.q, dtype=np.float64)
            q_goal = torch.as_tensor(
                q_goal_np,
                device=start_state.position.device,
                dtype=start_state.position.dtype,
            ).view(1, -1)
            goal_state = JointState.from_position(
                q_goal,
                joint_names=getattr(start_state, "joint_names", None),
            )
            result = _plan_single_js_with_config(motion_gen, start_state, goal_state, plan_config)
            last_result = result
            success = _is_success(result)
            info["attempts"][-1]["joint_space"].append(
                {
                    "q_linf": _linf_to_seed(q_goal_np, start_q),
                    "success": success,
                    "status": str(getattr(result, "status", None)),
                }
            )
            if success:
                info["success"] = True
                return result, info

    return last_result, info


def install_ssik_motiongen_patch(args: argparse.Namespace) -> None:
    if args.yam_ssik_mode == "off":
        return

    try:
        import ssik.prebuilt.yam_ik as yam_ik
    except ModuleNotFoundError as exc:
        if exc.name == "ssik":
            raise SystemExit(
                "ssik is not installed in this TiPToP Python environment. Install it with:\n"
                "  pixi run python -m pip install ssik"
            ) from exc
        raise

    from curobo.wrap.reacher.motion_gen import MotionGen

    if getattr(MotionGen.plan_single, "_yam_ssik_patch", False):
        return

    original_plan_single = MotionGen.plan_single
    calls = {"n": 0}
    transforms = _transform_candidates(args.yam_ssik_transform)

    def plan_single_ssik(self, start_state, goal_pose, *plan_args, **plan_kwargs):
        calls["n"] += 1
        call_idx = calls["n"]
        active_idx = call_idx - args.yam_ssik_skip_calls
        if active_idx <= 0:
            if call_idx == 1:
                print(
                    "SSIK_REPLACE skipping initial plan_single calls: "
                    f"skip_calls={args.yam_ssik_skip_calls}",
                    flush=True,
                )
            return original_plan_single(self, start_state, goal_pose, *plan_args, **plan_kwargs)

        intercept = args.yam_ssik_max_calls <= 0 or active_idx <= args.yam_ssik_max_calls
        if not intercept:
            return original_plan_single(self, start_state, goal_pose, *plan_args, **plan_kwargs)

        start_q = start_state.position.detach().cpu().reshape(-1).numpy().astype(np.float64)[:6]
        goal_mat = _pose_to_matrix(goal_pose)
        print(
            f"SSIK_REPLACE call={call_idx} active_call={active_idx} mode={args.yam_ssik_mode} "
            f"target={_pose_summary(goal_mat)}",
            flush=True,
        )

        if args.yam_ssik_mode == "compare":
            for transform_name, link_6_from_goal_ee in transforms:
                solutions = _candidate_qs(
                    yam_ik=yam_ik,
                    world_from_goal_ee=goal_mat,
                    link_6_from_goal_ee=link_6_from_goal_ee,
                    q_seed=start_q,
                    max_solutions=args.yam_ssik_max_solutions,
                    respect_limits=args.yam_ssik_respect_limits,
                )
                best = None if not solutions else _linf_to_seed(np.asarray(solutions[0].q), start_q)
                print(
                    f"SSIK_REPLACE call={call_idx} transform={transform_name} "
                    f"solutions={len(solutions)} best_linf={best}",
                    flush=True,
                )
            return original_plan_single(self, start_state, goal_pose, *plan_args, **plan_kwargs)

        best_status = None
        total_solutions = 0
        for transform_name, _link_6_from_goal_ee in transforms:
            result, info = plan_single_pose_with_ssik(
                motion_gen=self,
                start_state=start_state,
                goal_pose=goal_pose,
                plan_config=plan_args[0] if plan_args else plan_kwargs.get("plan_config"),
                transform_name=transform_name,
                max_solutions=args.yam_ssik_max_solutions,
                respect_limits=args.yam_ssik_respect_limits,
            )
            total_solutions += info["solutions_total"]
            best = None
            for attempt_info in info["attempts"]:
                if attempt_info["best_linf"] is not None:
                    best = attempt_info["best_linf"] if best is None else min(best, attempt_info["best_linf"])
            print(
                f"SSIK_REPLACE call={call_idx} transform={transform_name} "
                f"solutions={info['solutions_total']} best_linf={best}",
                flush=True,
            )

            sol_idx = 0
            for attempt_info in info["attempts"]:
                for js_attempt in attempt_info["joint_space"]:
                    sol_idx += 1
                    best_status = js_attempt["status"]
                    success = js_attempt["success"]
                    print(
                        f"SSIK_REPLACE call={call_idx} transform={attempt_info['transform']} "
                        f"js_attempt={sol_idx}/{info['solutions_total']} "
                        f"q_linf={js_attempt['q_linf']:.6g} "
                        f"success={success} status={best_status}",
                        flush=True,
                    )
                    if success:
                        return result

            if result is not None:
                best_status = getattr(result, "status", None)

        if not args.yam_ssik_no_fallback:
            print(
                f"SSIK_REPLACE call={call_idx} no_joint_space_success "
                f"solutions_tried={total_solutions}; falling back to original cuRobo pose planning",
                flush=True,
            )
            return original_plan_single(self, start_state, goal_pose, *plan_args, **plan_kwargs)

        print(
            f"SSIK_REPLACE call={call_idx} no_joint_space_success "
            f"solutions_tried={total_solutions}; returning last failed result status={best_status}",
            flush=True,
        )
        if "result" in locals() and result is not None:
            return result
        return original_plan_single(self, start_state, goal_pose, *plan_args, **plan_kwargs)

    plan_single_ssik._yam_ssik_patch = True
    MotionGen.plan_single = plan_single_ssik
    print(
        "YAM ssik replacement installed: "
        f"mode={args.yam_ssik_mode}, transform={args.yam_ssik_transform}, "
        f"max_solutions={args.yam_ssik_max_solutions}, "
        f"skip_calls={args.yam_ssik_skip_calls}, "
        f"fallback={not args.yam_ssik_no_fallback}",
        flush=True,
    )


def attach_to_yam_debug_runner(yam_debug, ssik_args: argparse.Namespace) -> None:
    """Install ssik after the YAM/TiPToP runtime patches are applied."""
    original_install_yam_debug_patches = yam_debug._install_yam_debug_patches

    def install_yam_debug_patches_with_ssik(*args, **kwargs):
        original_install_yam_debug_patches(*args, **kwargs)
        install_ssik_motiongen_patch(ssik_args)

    yam_debug._install_yam_debug_patches = install_yam_debug_patches_with_ssik
