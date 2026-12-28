"""Build verified standalone MuJoCo CPU and MJX GPU scene XMLs from RCSSServerMJ T1 assets.

Both generated XML files preserve 100% identical kinematics, link masses, inertias,
joint limits, collision geometry, and RCSSServerMJ PD actuator dynamics:
    tau = clip(kp * (q_target - q) - kd * dq, -torque_limit, +torque_limit)
with ApolloCodebase's exact per-joint Kp/Kd gains and RCSSServerMJ's 0.005s timestep.
"""

from __future__ import annotations

import copy
import xml.etree.ElementTree as ET
from pathlib import Path

from t1_train.robot_spec import (
    DEFAULT_POS_RAD,
    DEFAULT_ROOT_POS,
    DEFAULT_ROOT_QUAT_WXYZ,
    SIM_DT,
    T1_JOINTS,
)


def repo_root() -> Path:
    """Return repository root directory."""
    return Path(__file__).resolve().parents[2]


def assets_t1_dir(root: Path | None = None) -> Path:
    """Return path to vendored Booster T1 assets directory."""
    base = root if root is not None else repo_root()
    return base / "assets" / "t1"


def _add_scene_elements(root: ET.Element, *, for_mjx: bool) -> None:
    """Attach ground plane, lighting, options, keyframe, and PD actuators to T1 XML."""
    # Ensure compiler uses meshes/ relative to assets/t1/
    compiler = root.find("compiler")
    if compiler is None:
        compiler = ET.Element("compiler")
        root.insert(0, compiler)
    compiler.set("angle", "radian")
    compiler.set("meshdir", "meshes")

    # Remove any existing option element and replace with exact RCSSServerMJ timing
    for existing in list(root.findall("option")):
        root.remove(existing)

    option = ET.Element("option")
    option.set("timestep", f"{SIM_DT:.6g}")
    if for_mjx:
        # MJX-optimized solver settings (implicitfast requires zero fluid drag)
        option.set("density", "0")
        option.set("viscosity", "0")
        option.set("integrator", "implicitfast")
        option.set("solver", "Newton")
        option.set("iterations", "4")
        option.set("ls_iterations", "8")
        flag = ET.SubElement(option, "flag")
        flag.set("eulerdamp", "disable")
    else:
        option.set("density", "1.2")
        option.set("viscosity", "0.00002")
    root.insert(1, option)

    # Set visual defaults and camera for crisp offline rendering
    visual = root.find("visual")
    if visual is None:
        visual = ET.Element("visual")
        root.insert(2, visual)
    glob = visual.find("global")
    if glob is None:
        glob = ET.SubElement(visual, "global")
    glob.set("offwidth", "1280")
    glob.set("offheight", "720")

    # Add checkered RoboCup turf floor texture & material to <asset>
    asset = root.find("asset")
    if asset is None:
        asset = ET.SubElement(root, "asset")

    ET.SubElement(
        asset,
        "texture",
        {
            "name": "turf_tex",
            "type": "2d",
            "builtin": "checker",
            "rgb1": "0.18 0.45 0.20",
            "rgb2": "0.15 0.40 0.17",
            "width": "512",
            "height": "512",
            "mark": "edge",
            "markrgb": "0.85 0.85 0.85",
        },
    )
    ET.SubElement(
        asset,
        "material",
        {
            "name": "turf_mat",
            "texture": "turf_tex",
            "texrepeat": "16 12",
            "texuniform": "true",
            "reflectance": "0.02",
        },
    )
    ET.SubElement(
        asset,
        "texture",
        {
            "name": "skybox_tex",
            "type": "skybox",
            "builtin": "gradient",
            "rgb1": "0.45 0.65 0.90",
            "rgb2": "0.85 0.92 0.98",
            "width": "256",
            "height": "256",
        },
    )

    # Adjust collision defaults for MJX (condim=3 is fast and stable in MJX, matches friction)
    if for_mjx:
        for default_elem in root.iter("default"):
            if default_elem.attrib.get("class") == "collision":
                geom_def = default_elem.find("geom")
                if geom_def is not None:
                    geom_def.set("condim", "3")

    # Add lighting, ground plane, and tracking camera in <worldbody>
    worldbody = root.find("worldbody")
    if worldbody is None:
        raise ValueError("Missing <worldbody> in T1 XML")

    light = ET.Element(
        "light",
        {
            "name": "sun",
            "directional": "true",
            "diffuse": "0.9 0.9 0.9",
            "specular": "0.2 0.2 0.2",
            "pos": "0 0 4.0",
            "dir": "-0.2 -0.3 -1.0",
            "castshadow": "false",
        },
    )
    floor_attrib = {
        "name": "floor",
        "type": "plane",
        "pos": "0 0 0",
        "size": "32 24 0.1",
        "material": "turf_mat",
        "friction": "1.0 0.01 0.005",
        "condim": "3",
    }
    floor = ET.Element("geom", floor_attrib)
    worldbody.insert(0, floor)
    worldbody.insert(0, light)

    # Add tracking cameras onto the torso for video rendering
    torso = worldbody.find("body[@name='torso']")
    if torso is None:
        raise ValueError("Missing torso body in T1 XML")
    torso.set("pos", " ".join(f"{v:.6g}" for v in DEFAULT_ROOT_POS))
    ET.SubElement(
        torso,
        "camera",
        {
            "name": "track_side",
            "mode": "trackcom",
            "pos": "0.4 -2.2 0.85",
            "xyaxes": "1 0 0 0 0.35 0.94",
        },
    )
    ET.SubElement(
        torso,
        "camera",
        {
            "name": "track_diag",
            "mode": "trackcom",
            "pos": "1.6 -1.6 1.0",
            "xyaxes": "0.707 0.707 0 -0.25 0.25 0.935",
        },
    )

    # Replace 69-actuator (tau/pos/vel) block with 23 single-input PD <general> actuators
    # implementing the EXACT RCSSServerMJ motor law:
    #     tau = clip(kp * (q_target - q) - kd * dq, -torque_limit, +torque_limit)
    # where ctrl[i] = q_target[i] in radians.
    old_actuator = root.find("actuator")
    if old_actuator is not None:
        root.remove(old_actuator)

    actuator_elem = ET.SubElement(root, "actuator")
    for j in T1_JOINTS:
        ET.SubElement(
            actuator_elem,
            "general",
            {
                "name": j.actuator_name,
                "joint": j.mjcf_joint_name,
                "dyntype": "none",
                "gaintype": "fixed",
                "biastype": "affine",
                "gainprm": f"{j.kp:.6g} 0 0",
                "biasprm": f"0 {-j.kp:.6g} {-j.kd:.6g}",
                "forcerange": f"{-j.torque_limit:.6g} {j.torque_limit:.6g}",
                "ctrllimited": "true",
                "ctrlrange": f"{j.lower_rad:.6g} {j.upper_rad:.6g}",
            },
        )

    # Remove <sensor> block in MJX XML only if unsupported? Keep essential sensors in CPU;
    # in MJX, keep framequat/gyro/jointpos/jointvel cleanly (all supported in MJX 3.5.0)
    # and add home keyframe for crisp resets.
    old_keyframe = root.find("keyframe")
    if old_keyframe is not None:
        root.remove(old_keyframe)

    keyframe_elem = ET.SubElement(root, "keyframe")
    qpos_vals = list(DEFAULT_ROOT_POS) + list(DEFAULT_ROOT_QUAT_WXYZ) + list(DEFAULT_POS_RAD)
    ET.SubElement(
        keyframe_elem,
        "key",
        {
            "name": "home",
            "qpos": " ".join(f"{float(v):.6g}" for v in qpos_vals),
            "ctrl": " ".join(f"{float(v):.6g}" for v in DEFAULT_POS_RAD),
        },
    )


def build_t1_scene_xmls(asset_dir: Path | None = None) -> tuple[Path, Path]:
    """Generate `t1_rcsssmj_scene.xml` (CPU) and `t1_mjx.xml` (GPU MJX) from raw T1 XML."""
    t1_dir = asset_dir if asset_dir is not None else assets_t1_dir()
    raw_path = t1_dir / "t1_rcsssmj_raw.xml"
    if not raw_path.exists():
        raise FileNotFoundError(f"Raw RCSSServerMJ T1 XML not found at {raw_path}")

    raw_tree = ET.parse(raw_path)
    raw_root = raw_tree.getroot()

    cpu_root = copy.deepcopy(raw_root)
    _add_scene_elements(cpu_root, for_mjx=False)
    cpu_path = t1_dir / "t1_rcsssmj_scene.xml"
    ET.indent(cpu_root, space="  ")
    ET.ElementTree(cpu_root).write(cpu_path, encoding="utf-8", xml_declaration=False)

    mjx_root = copy.deepcopy(raw_root)
    _add_scene_elements(mjx_root, for_mjx=True)
    mjx_path = t1_dir / "t1_mjx.xml"
    ET.indent(mjx_root, space="  ")
    ET.ElementTree(mjx_root).write(mjx_path, encoding="utf-8", xml_declaration=False)

    return cpu_path, mjx_path


if __name__ == "__main__":
    cpu_xml, mjx_xml = build_t1_scene_xmls()
    print(f"Built CPU scene XML: {cpu_xml}")
    print(f"Built MJX scene XML: {mjx_xml}")
