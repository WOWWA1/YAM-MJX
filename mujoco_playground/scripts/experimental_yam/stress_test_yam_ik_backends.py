#!/usr/bin/env python3
"""Find YAM target poses where cuRobo pose IK fails but ssik succeeds.

This is a pose-level stress test for the exact seam we changed:

    old: MotionGen.plan_single(start_q, target_pose)
    new: ssik.solve(target_pose as link_6) -> MotionGen.plan_single_js(q_goal)

It does not call TiPToP perception or task planning. Instead, it samples
pick-like end-effector poses around the cube and compares both backends under
the same cuRobo motion planner/world setup.
"""

from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

SCRIPTS_DIR = Path(__file__).resolve().parents[1]
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import run_tiptop_h5_yam_debug as yam_runner  # noqa: E402
from yam_ssik_motion_patch import _is_success, plan_single_pose_with_ssik  # noqa: E402


DEFAULT_Q_CAPTURE = np.array(
    [-0.0368123903, 0.8585107195, 1.4494163424, -1.1568245975, -0.0783932250, -0.0097276265],
    dtype=np.float64,
)
DEFAULT_CUBE_POS = np.array([0.45, 0.0, 0.025], dtype=np.float64)


def _parse_vec(text: str, expected: int, label: str) -> np.ndarray:
    values = np.array([float(part.strip()) for part in text.split(",") if part.strip()], dtype=np.float64)
    if values.shape != (expected,):
        raise argparse.ArgumentTypeError(f"{label} must have {expected} comma-separated values")
    return values


def _topdown_pose(xyz: np.ndarray, yaw: float) -> np.ndarray:
    """Build a top-down EE pose with z-axis pointing toward the table."""
    c = float(np.cos(yaw))
    s = float(np.sin(yaw))
    pose = np.eye(4, dtype=np.float64)
    pose[:3, 0] = [c, s, 0.0]
    pose[:3, 1] = [s, -c, 0.0]
    pose[:3, 2] = [0.0, 0.0, -1.0]
    pose[:3, 3] = xyz
    return pose


def _status(result: object | None) -> str | None:
    if result is None:
        return None
    return str(getattr(result, "status", None))


def _load_start_q(h5_path: Path | None) -> np.ndarray:
    if h5_path is None or not h5_path.exists():
        return DEFAULT_Q_CAPTURE.copy()

    observation = yam_runner._tiptop_h5_module().load_h5_observation(h5_path)
    q_init = np.asarray(observation.q_init, dtype=np.float64)
    return yam_runner._mujoco_q_to_curobo(q_init).astype(np.float64, copy=False)


def _sample_targets(args: argparse.Namespace) -> list[dict[str, Any]]:
    rng = np.random.default_rng(args.seed)
    targets: list[dict[str, Any]] = []

    # Seed the search with the two poses TiPToP usually plans for pick:
    # approach above the cube and final grasp near the cube top.
    for z, label in ((args.approach_z, "canonical_approach"), (args.grasp_z, "canonical_grasp")):
        for yaw in np.linspace(-np.pi, np.pi, num=max(args.yaw_seeds, 1), endpoint=False):
            targets.append(
                {
                    "label": label,
                    "xyz": [float(args.cube_pos[0]), float(args.cube_pos[1]), float(z)],
                    "yaw": float(yaw),
                }
            )

    for idx in range(args.samples):
        radius = args.xy_radius * np.sqrt(rng.uniform(0.0, 1.0))
        theta = rng.uniform(-np.pi, np.pi)
        xyz = args.cube_pos.copy()
        xyz[0] += radius * np.cos(theta)
        xyz[1] += radius * np.sin(theta)
        xyz[2] = rng.uniform(args.z_min, args.z_max)
        targets.append(
            {
                "label": f"random_{idx:04d}",
                "xyz": [float(v) for v in xyz],
                "yaw": float(rng.uniform(-np.pi, np.pi)),
            }
        )

    return targets


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--h5-path", type=Path, default=Path("/tmp/yam_tiptop_obs.h5"))
    parser.add_argument("--output-json", type=Path, default=Path("/tmp/yam_ik_backend_stress.json"))
    parser.add_argument("--samples", type=int, default=96)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--num-particles", type=int, default=64)
    parser.add_argument("--timeout", type=float, default=0.25)
    parser.add_argument("--max-examples", type=int, default=8)
    parser.add_argument("--no-stop-after-examples", action="store_true")
    parser.add_argument("--cube-pos", type=lambda s: _parse_vec(s, 3, "cube-pos"), default=DEFAULT_CUBE_POS)
    parser.add_argument("--xy-radius", type=float, default=0.12)
    parser.add_argument("--z-min", type=float, default=0.035)
    parser.add_argument("--z-max", type=float, default=0.18)
    parser.add_argument("--grasp-z", type=float, default=0.045)
    parser.add_argument("--approach-z", type=float, default=0.095)
    parser.add_argument("--yaw-seeds", type=int, default=24)
    parser.add_argument("--ssik-transform", choices=("curobo-wxyz", "intended-xyzw", "identity", "all"), default="curobo-wxyz")
    parser.add_argument("--ssik-max-solutions", type=int, default=8)
    parser.add_argument("--ssik-no-respect-limits", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    yam_runner._prepare_tiptop_package_dir()
    yam_runner._check_tiptop_dependencies()
    yam_runner._install_yam_tiptop_config()

    import torch
    from curobo.types.math import Pose
    from curobo.types.state import JointState
    from curobo.wrap.reacher.motion_gen import MotionGenPlanConfig
    from tiptop.motion_planning import build_curobo_solvers

    q_start_np = _load_start_q(args.h5_path)
    ik_solver, motion_gen, _world_cfg = build_curobo_solvers(args.num_particles, 50, include_workspace=False)
    del ik_solver

    q_start = motion_gen.tensor_args.to_device(q_start_np)
    start_js = JointState.from_position(q_start[None])
    plan_config = MotionGenPlanConfig(timeout=args.timeout, enable_finetune_trajopt=False)

    targets = _sample_targets(args)
    rows: list[dict[str, Any]] = []
    examples: list[dict[str, Any]] = []
    stats = {
        "old_success_new_success": 0,
        "old_fail_new_success": 0,
        "old_success_new_fail": 0,
        "old_fail_new_fail": 0,
    }

    started = time.perf_counter()
    for idx, target in enumerate(targets, start=1):
        pose_np = _topdown_pose(np.asarray(target["xyz"], dtype=np.float64), float(target["yaw"]))
        pose_tensor = motion_gen.tensor_args.to_device(pose_np)
        goal_pose = Pose.from_matrix(pose_tensor)

        old_result = motion_gen.plan_single(start_js, goal_pose, plan_config)
        old_success = _is_success(old_result)

        ssik_result, ssik_info = plan_single_pose_with_ssik(
            motion_gen=motion_gen,
            start_state=start_js,
            goal_pose=goal_pose,
            plan_config=plan_config,
            transform_name=args.ssik_transform,
            max_solutions=args.ssik_max_solutions,
            respect_limits=not args.ssik_no_respect_limits,
        )
        ssik_success = _is_success(ssik_result)

        if old_success and ssik_success:
            category = "old_success_new_success"
        elif (not old_success) and ssik_success:
            category = "old_fail_new_success"
        elif old_success and (not ssik_success):
            category = "old_success_new_fail"
        else:
            category = "old_fail_new_fail"
        stats[category] += 1

        row = {
            "index": idx,
            "category": category,
            "label": target["label"],
            "xyz": target["xyz"],
            "yaw": target["yaw"],
            "old_success": old_success,
            "old_status": _status(old_result),
            "ssik_success": ssik_success,
            "ssik_status": _status(ssik_result),
            "ssik": ssik_info,
        }
        rows.append(row)

        if category == "old_fail_new_success":
            examples.append(row)
            print(
                "FOUND old_fail_new_success "
                f"idx={idx} label={target['label']} xyz={target['xyz']} yaw={target['yaw']:.6f} "
                f"old_status={row['old_status']} ssik_status={row['ssik_status']}",
                flush=True,
            )

        if args.verbose and (idx % 10 == 0 or category == "old_fail_new_success"):
            print(f"{idx}/{len(targets)} {category} stats={stats}", flush=True)

        if examples and len(examples) >= args.max_examples and not args.no_stop_after_examples:
            break

    elapsed = time.perf_counter() - started
    output = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "elapsed_sec": elapsed,
        "args": {
            **{k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
            "cube_pos": [float(v) for v in args.cube_pos],
        },
        "q_start": [float(v) for v in q_start_np],
        "stats": stats,
        "examples": examples,
        "rows": rows,
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    with args.output_json.open("w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)

    print("summary:")
    print(json.dumps({"stats": stats, "examples": len(examples), "elapsed_sec": elapsed}, indent=2))
    print(f"wrote {args.output_json}")


if __name__ == "__main__":
    main()
