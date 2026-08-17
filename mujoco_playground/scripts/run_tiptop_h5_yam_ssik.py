#!/usr/bin/env python3
"""Run TiPToP H5 planning for YAM with ssik-backed IK.

This is the preferred YAM + TiPToP simulator entrypoint. It reuses the existing
YAM H5 runner for observation/perception/planning setup, then replaces only the
cuRobo pose-IK seam:

    MotionGen.plan_single(target_pose)
      -> ssik.solve(link_6 target)
      -> MotionGen.plan_single_js(q_goal)

cuRobo still performs trajectory optimization and collision checking.
"""

from __future__ import annotations

from pathlib import Path
import sys


SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import run_tiptop_h5_yam_debug as yam_runner  # noqa: E402
from yam_ssik_motion_patch import attach_to_yam_debug_runner, parse_ssik_args  # noqa: E402


def main() -> None:
    ssik_args, base_argv = parse_ssik_args(sys.argv[1:], default_skip_calls=64)

    if "--output-dir" not in base_argv:
        base_argv.extend(["--output-dir", "/tmp/tiptop_yam_ssik"])

    sys.argv = [sys.argv[0], *base_argv]
    attach_to_yam_debug_runner(yam_runner, ssik_args)
    yam_runner.main()


if __name__ == "__main__":
    main()
