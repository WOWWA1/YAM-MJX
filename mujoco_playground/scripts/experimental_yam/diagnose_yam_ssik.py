"""Compare ssik's prebuilt YAM IK/FK against the local MuJoCo YAM model.

Phase 1 for trying ssik in the TiPToP/YAM stack:

1. Load ``ssik.prebuilt.yam_ik``.
2. Load the MuJoCo Menagerie YAM model used by our simulator.
3. Compare FK(q) for several q values at the ``link_6`` body.
4. Ask ssik to solve each MuJoCo-generated target and report whether it can
   recover a nearby q branch.

This script intentionally checks the bare arm frame only:
``base_link -> link_6``. Tool/fingertip calibration is a later step.
"""

from __future__ import annotations

import argparse
import importlib
import math
from pathlib import Path
import sys
from typing import Iterable

import mujoco
import numpy as np

SCRIPTS_DIR = Path(__file__).resolve().parents[1]
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from yam_assets import require_yam_file  # noqa: E402


DEFAULT_QS = np.array(
    [
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 1.047, 1.047, 0.0, 0.0, 0.0],
        [-0.0368123903, 0.8585107195, 1.4494163424, -1.1568245975, -0.0783932250, -0.0097276265],
        [0.0631876097, 0.8585107195, 1.4494163424, -1.1568245975, -0.0783932250, -0.0097276265],
    ],
    dtype=np.float64,
)


def _parse_q(text: str) -> np.ndarray:
    values = np.array([float(part.strip()) for part in text.split(",") if part.strip()], dtype=np.float64)
    if values.shape != (6,):
        raise argparse.ArgumentTypeError("Expected six comma-separated joint values")
    return values


def _pose_from_body(model: mujoco.MjModel, data: mujoco.MjData, body_name: str) -> np.ndarray:
    body_id = model.body(body_name).id
    pose = np.eye(4, dtype=np.float64)
    pose[:3, :3] = data.xmat[body_id].reshape(3, 3)
    pose[:3, 3] = data.xpos[body_id]
    return pose


def _mujoco_link_pose(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    q: np.ndarray,
    *,
    base_body: str,
    ee_body: str,
) -> np.ndarray:
    mujoco.mj_resetData(model, data)
    try:
        home_id = model.key("home").id
        data.qpos[:] = model.key_qpos[home_id]
        data.ctrl[:] = model.key_ctrl[home_id]
    except KeyError:
        pass

    data.qpos[:6] = q
    if model.nu >= 6:
        data.ctrl[:6] = q
    mujoco.mj_forward(model, data)

    world_from_base = _pose_from_body(model, data, base_body)
    world_from_ee = _pose_from_body(model, data, ee_body)
    return np.linalg.inv(world_from_base) @ world_from_ee


def _as_transform(value: object, label: str) -> np.ndarray:
    arr = np.asarray(value, dtype=np.float64)
    if arr.shape == (4, 4):
        return arr
    if arr.shape == (16,):
        return arr.reshape(4, 4)
    raise ValueError(f"{label} did not return a 4x4 transform; got shape {arr.shape}")


def _rotation_error_rad(a: np.ndarray, b: np.ndarray) -> float:
    rel = a[:3, :3].T @ b[:3, :3]
    cos_theta = (np.trace(rel) - 1.0) * 0.5
    return float(math.acos(float(np.clip(cos_theta, -1.0, 1.0))))


def _pose_errors(a: np.ndarray, b: np.ndarray) -> tuple[float, float, float]:
    pos_err = float(np.linalg.norm(a[:3, 3] - b[:3, 3]))
    rot_err = _rotation_error_rad(a, b)
    fro_err = float(np.linalg.norm(a - b))
    return pos_err, rot_err, fro_err


def _wrap_delta(q_a: np.ndarray, q_b: np.ndarray) -> np.ndarray:
    return np.arctan2(np.sin(q_a - q_b), np.cos(q_a - q_b))


def _format_q(q: np.ndarray) -> str:
    return "[" + ", ".join(f"{float(v): .6f}" for v in q) + "]"


def _sample_qs(model: mujoco.MjModel, rng: np.random.Generator, count: int) -> list[np.ndarray]:
    if count <= 0:
        return []
    ranges = np.asarray(model.jnt_range[:6], dtype=np.float64)
    low = ranges[:, 0]
    high = ranges[:, 1]
    margin = np.minimum((high - low) * 0.05, 0.05)
    low = low + margin
    high = high - margin
    return [rng.uniform(low, high).astype(np.float64) for _ in range(count)]


def _load_ssik_yam():
    try:
        return importlib.import_module("ssik.prebuilt.yam_ik")
    except ModuleNotFoundError as exc:
        if exc.name == "ssik":
            raise SystemExit(
                "ssik is not installed in this Python environment. Install it with:\n"
                "  pip install ssik\n"
                "or from the TiPToP pixi env:\n"
                "  pixi run python -m pip install ssik"
            ) from exc
        raise


def _best_solution_delta(solutions: Iterable[object], q_ref: np.ndarray) -> tuple[int | None, float | None, np.ndarray | None]:
    best_idx = None
    best_linf = None
    best_q = None
    for idx, sol in enumerate(solutions):
        q = np.asarray(getattr(sol, "q"), dtype=np.float64)
        delta = _wrap_delta(q, q_ref)
        linf = float(np.max(np.abs(delta)))
        if best_linf is None or linf < best_linf:
            best_idx = idx
            best_linf = linf
            best_q = q
    return best_idx, best_linf, best_q


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-body", default="arm", help="MuJoCo body corresponding to ssik BASE_LINK.")
    parser.add_argument("--ee-body", default="link_6", help="MuJoCo body corresponding to ssik EE_LINK.")
    parser.add_argument("--random-count", type=int, default=4)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--q", action="append", type=_parse_q, default=[], help="Extra six-value q to test.")
    parser.add_argument("--respect-limits", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--max-solutions", type=int, default=None)
    parser.add_argument(
        "--recovery-tol-rad",
        type=float,
        default=5e-3,
        help="Wrapped joint-space tolerance for counting an ssik solution as recovering the original q.",
    )
    args = parser.parse_args()

    yam_ik = _load_ssik_yam()
    yam_xml = require_yam_file("yam.xml")
    model = mujoco.MjModel.from_xml_path(str(yam_xml))
    data = mujoco.MjData(model)

    print("ssik module: ssik.prebuilt.yam_ik")
    for attr in ("BASE_LINK", "EE_LINK", "DOF"):
        print(f"  {attr}: {getattr(yam_ik, attr, '<missing>')}")
    print(f"MuJoCo model: {yam_xml}")
    print(f"  base_body: {args.base_body}")
    print(f"  ee_body: {args.ee_body}")
    print(f"  joint_names: {[model.joint(i).name for i in range(6)]}")
    print()

    rng = np.random.default_rng(args.seed)
    qs = [q.copy() for q in DEFAULT_QS]
    qs.extend(_sample_qs(model, rng, args.random_count))
    qs.extend(args.q)

    max_pos = 0.0
    max_rot = 0.0
    max_fro = 0.0
    recoveries = 0

    for idx, q in enumerate(qs, start=1):
        mj_t = _mujoco_link_pose(model, data, q, base_body=args.base_body, ee_body=args.ee_body)
        ssik_t = _as_transform(yam_ik.fk(q), "yam_ik.fk")
        pos_err, rot_err, fro_err = _pose_errors(mj_t, ssik_t)
        max_pos = max(max_pos, pos_err)
        max_rot = max(max_rot, rot_err)
        max_fro = max(max_fro, fro_err)

        solve_kwargs = {"respect_limits": args.respect_limits}
        if args.max_solutions is not None:
            solve_kwargs["max_solutions"] = args.max_solutions
        solutions = yam_ik.solve(mj_t, q_seed=q, **solve_kwargs)
        best_idx, best_linf, best_q = _best_solution_delta(solutions, q)
        recovered = best_linf is not None and best_linf < args.recovery_tol_rad
        recoveries += int(recovered)

        print(f"case {idx}:")
        print(f"  q: {_format_q(q)}")
        print(f"  FK errors: pos={pos_err:.6g} m rot={math.degrees(rot_err):.6g} deg fro={fro_err:.6g}")
        print(f"  solve(MuJoCo FK target): {len(solutions)} solution(s)")
        if best_q is None:
            print("  nearest solution: <none>")
        else:
            print(
                "  nearest solution: "
                f"idx={best_idx} q_linf_delta={best_linf:.6g} rad "
                f"recovered_original={recovered}"
            )
            print(f"  nearest q: {_format_q(best_q)}")
        print()

    print("summary:")
    print(f"  tested_cases: {len(qs)}")
    print(f"  max_fk_pos_err_m: {max_pos:.6g}")
    print(f"  max_fk_rot_err_deg: {math.degrees(max_rot):.6g}")
    print(f"  max_fk_fro_err: {max_fro:.6g}")
    print(f"  recovery_tol_rad: {args.recovery_tol_rad:.6g}")
    print(f"  recovered_original_q: {recoveries}/{len(qs)}")
    if max_pos < 1e-5 and max_rot < 1e-4:
        print("  verdict: ssik FK appears aligned with the local MuJoCo link_6 frame")
    else:
        print("  verdict: ssik FK does not match local MuJoCo link_6 closely enough yet")


if __name__ == "__main__":
    main()
