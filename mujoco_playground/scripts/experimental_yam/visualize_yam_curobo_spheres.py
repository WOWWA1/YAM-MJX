#!/usr/bin/env python3
"""Visualize generated YAM cuRobo collision spheres on the MuJoCo YAM model."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import tempfile
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
import yaml

SCRIPTS_DIR = Path(__file__).resolve().parents[1]
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from save_tiptop_h5_from_yam import DEFAULT_Q_CAPTURE, _camera_xyaxes, _parse_vec
from yam_assets import YAM_DIR, require_yam_file


DEFAULT_ASSETS_DIR = Path(__file__).resolve().parents[2] / "tiptop_yam_assets"
BODY_NAME_MAP = {
    # cuRobo's base_link corresponds to the top-level MuJoCo arm body.
    "base_link": "arm",
}

LINK_COLORS = {
    "base_link": "1.0 0.25 0.15 0.35",
    "link_1": "1.0 0.55 0.05 0.35",
    "link_2": "1.0 0.9 0.05 0.35",
    "link_3": "0.1 0.95 0.25 0.35",
    "link_4": "0.0 0.7 1.0 0.35",
    "link_5": "0.35 0.2 1.0 0.35",
    "link_6": "1.0 0.0 0.85 0.35",
}


def _load_collision_spheres(yaml_path: Path) -> dict[str, list[dict[str, object]]]:
    with yaml_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    return cfg["robot_cfg"]["kinematics"]["collision_spheres"]


def _find_body(root: ET.Element, name: str) -> ET.Element | None:
    for body in root.iter("body"):
        if body.get("name") == name:
            return body
    return None


def _add_camera(root: ET.Element, camera_pos: np.ndarray, camera_target: np.ndarray, fovy: float) -> None:
    worldbody = root.find("worldbody")
    if worldbody is None:
        raise ValueError("MuJoCo XML has no worldbody")

    x_axis, y_axis = _camera_xyaxes(camera_pos, camera_target)
    camera = ET.SubElement(worldbody, "camera")
    camera.set("name", "curobo_spheres_cam")
    camera.set("pos", " ".join(f"{v:.9g}" for v in camera_pos))
    camera.set("xyaxes", " ".join(f"{v:.9g}" for v in np.concatenate([x_axis, y_axis])))
    camera.set("fovy", f"{fovy:.9g}")


def _set_offscreen_size(root: ET.Element, width: int, height: int) -> None:
    visual = root.find("visual")
    if visual is None:
        visual = ET.SubElement(root, "visual")
    global_visual = visual.find("global")
    if global_visual is None:
        global_visual = ET.SubElement(visual, "global")
    global_visual.set("offwidth", str(width))
    global_visual.set("offheight", str(height))


def _add_sphere_geoms(
    root: ET.Element,
    collision_spheres: dict[str, list[dict[str, object]]],
    group: int,
    alpha_scale: float,
) -> tuple[int, list[str]]:
    missing: list[str] = []
    count = 0
    for link_name, spheres in collision_spheres.items():
        if link_name == "attached_object":
            continue
        body_name = BODY_NAME_MAP.get(link_name, link_name)
        body = _find_body(root, body_name)
        if body is None:
            missing.append(f"{link_name} -> {body_name}")
            continue
        rgba = LINK_COLORS.get(link_name, "1.0 1.0 1.0 0.35").split()
        rgba[3] = f"{float(rgba[3]) * alpha_scale:.6g}"
        for idx, sphere in enumerate(spheres):
            center = sphere["center"]
            radius = float(sphere["radius"])
            geom = ET.SubElement(body, "geom")
            geom.set("name", f"curobo_sphere_{link_name}_{idx}")
            geom.set("type", "sphere")
            geom.set("pos", " ".join(f"{float(v):.9g}" for v in center))
            geom.set("size", f"{radius:.9g}")
            geom.set("rgba", " ".join(rgba))
            geom.set("contype", "0")
            geom.set("conaffinity", "0")
            geom.set("group", str(group))
            count += 1
    return count, missing


def _write_overlay_xml(
    yaml_path: Path,
    output_xml: Path,
    camera_pos: np.ndarray,
    camera_target: np.ndarray,
    fovy: float,
    group: int,
    alpha_scale: float,
    width: int,
    height: int,
) -> tuple[int, list[str]]:
    source_xml = require_yam_file("yam.xml")
    tree = ET.parse(source_xml)
    root = tree.getroot()
    compiler = root.find("compiler")
    if compiler is not None:
        compiler.set("meshdir", str(YAM_DIR / "assets"))
    collision_spheres = _load_collision_spheres(yaml_path)
    count, missing = _add_sphere_geoms(root, collision_spheres, group=group, alpha_scale=alpha_scale)
    _add_camera(root, camera_pos=camera_pos, camera_target=camera_target, fovy=fovy)
    _set_offscreen_size(root, width=width, height=height)

    ET.indent(tree, space="  ")
    output_xml.parent.mkdir(parents=True, exist_ok=True)
    tree.write(output_xml, encoding="utf-8", xml_declaration=True)
    return count, missing


def _write_base_xml(
    output_xml: Path,
    camera_pos: np.ndarray,
    camera_target: np.ndarray,
    fovy: float,
    width: int,
    height: int,
) -> None:
    source_xml = require_yam_file("yam.xml")
    tree = ET.parse(source_xml)
    root = tree.getroot()
    compiler = root.find("compiler")
    if compiler is not None:
        compiler.set("meshdir", str(YAM_DIR / "assets"))
    _add_camera(root, camera_pos=camera_pos, camera_target=camera_target, fovy=fovy)
    _set_offscreen_size(root, width=width, height=height)

    ET.indent(tree, space="  ")
    output_xml.parent.mkdir(parents=True, exist_ok=True)
    tree.write(output_xml, encoding="utf-8", xml_declaration=True)


def _set_home_pose(model: mujoco.MjModel, data: mujoco.MjData, q_capture: np.ndarray) -> None:
    home_id = model.key("home").id
    data.qpos[:] = model.key_qpos[home_id]
    data.ctrl[:] = model.key_ctrl[home_id]
    data.qpos[:6] = q_capture
    data.ctrl[:6] = q_capture
    if model.nq >= 8:
        data.qpos[6] = 0.03
        data.qpos[7] = -0.03
    if model.nu >= 7:
        data.ctrl[6] = 0.03
    mujoco.mj_forward(model, data)


def _render_rgb(xml_path: Path, width: int, height: int, q_capture: np.ndarray) -> np.ndarray:
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    data = mujoco.MjData(model)
    _set_home_pose(model, data, q_capture)
    with mujoco.Renderer(model, height=height, width=width) as renderer:
        renderer.update_scene(data, camera="curobo_spheres_cam")
        return renderer.render()


def _render_png(xml_path: Path, png_path: Path, width: int, height: int, q_capture: np.ndarray) -> None:
    import imageio.v3 as iio

    rgb = _render_rgb(xml_path, width=width, height=height, q_capture=q_capture)

    png_path.parent.mkdir(parents=True, exist_ok=True)
    iio.imwrite(png_path, rgb)


def _render_comparison_png(
    base_xml: Path,
    overlay_xml: Path,
    png_path: Path,
    width: int,
    height: int,
    q_capture: np.ndarray,
) -> None:
    import imageio.v3 as iio

    base = _render_rgb(base_xml, width=width, height=height, q_capture=q_capture)
    overlay = _render_rgb(overlay_xml, width=width, height=height, q_capture=q_capture)
    spacer = np.full((height, 12, 3), 24, dtype=np.uint8)
    combined = np.concatenate([base, spacer, overlay], axis=1)
    png_path.parent.mkdir(parents=True, exist_ok=True)
    iio.imwrite(png_path, combined)


def _parse_q(text: str) -> np.ndarray:
    return _parse_vec(text, 6, "q")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--assets-dir",
        type=Path,
        default=DEFAULT_ASSETS_DIR,
        help="Directory containing generated yam.yml.",
    )
    parser.add_argument("--output-xml", type=Path, default=Path("/tmp/yam_curobo_spheres.xml"))
    parser.add_argument("--png", type=Path, help="If set, render a PNG instead of only writing XML.")
    parser.add_argument(
        "--comparison-png",
        type=Path,
        help="Render side-by-side PNG: normal arm on the left, sphere overlay on the right.",
    )
    parser.add_argument("--viewer", action="store_true", help="Launch an interactive MuJoCo viewer.")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=900)
    parser.add_argument("--fovy", type=float, default=34.0)
    parser.add_argument("--camera-pos", type=lambda s: _parse_vec(s, 3, "camera-pos"), default=np.array([0.75, -0.65, 0.55]))
    parser.add_argument("--camera-target", type=lambda s: _parse_vec(s, 3, "camera-target"), default=np.array([0.18, -0.02, 0.22]))
    parser.add_argument("--q", type=_parse_q, default=DEFAULT_Q_CAPTURE)
    parser.add_argument("--group", type=int, default=5)
    parser.add_argument("--alpha-scale", type=float, default=1.0)
    args = parser.parse_args()

    yaml_path = args.assets_dir / "yam.yml"
    if not yaml_path.exists():
        raise FileNotFoundError(f"Could not find generated cuRobo YAML: {yaml_path}")

    count, missing = _write_overlay_xml(
        yaml_path=yaml_path,
        output_xml=args.output_xml,
        camera_pos=args.camera_pos,
        camera_target=args.camera_target,
        fovy=args.fovy,
        group=args.group,
        alpha_scale=args.alpha_scale,
        width=args.width,
        height=args.height,
    )
    print(f"Wrote overlay XML: {args.output_xml}")
    print(f"Added {count} cuRobo collision sphere geoms from: {yaml_path}")
    if missing:
        print("Missing MuJoCo bodies for these cuRobo links:")
        for item in missing:
            print(f"  - {item}")

    if args.png is not None:
        _render_png(args.output_xml, args.png, width=args.width, height=args.height, q_capture=args.q)
        print(f"Wrote PNG: {args.png}")

    if args.comparison_png is not None:
        base_xml = args.output_xml.with_name(f"{args.output_xml.stem}_no_spheres{args.output_xml.suffix}")
        _write_base_xml(
            output_xml=base_xml,
            camera_pos=args.camera_pos,
            camera_target=args.camera_target,
            fovy=args.fovy,
            width=args.width,
            height=args.height,
        )
        _render_comparison_png(
            base_xml=base_xml,
            overlay_xml=args.output_xml,
            png_path=args.comparison_png,
            width=args.width,
            height=args.height,
            q_capture=args.q,
        )
        print(f"Wrote comparison PNG: {args.comparison_png}")

    if args.viewer:
        import mujoco.viewer

        model = mujoco.MjModel.from_xml_path(str(args.output_xml))
        data = mujoco.MjData(model)
        _set_home_pose(model, data, args.q)
        print("Launching MuJoCo viewer with cuRobo collision spheres...")
        mujoco.viewer.launch(model, data)

    if args.output_xml.is_absolute() and args.output_xml.parent == Path("/tmp"):
        return
    # Keep relative output XML assets loadable by copying into YAM_DIR not needed:
    # MuJoCo meshdir remains relative to the source YAM XML's asset folder.


if __name__ == "__main__":
    main()
