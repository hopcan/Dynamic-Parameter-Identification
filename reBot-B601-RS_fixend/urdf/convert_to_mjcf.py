import csv
import math
import xml.etree.ElementTree as ET
from pathlib import Path, PurePosixPath


HERE = Path(__file__).resolve().parent
URDF_PATH = HERE / "ReBot_Arm_RS_sim.urdf"
CSV_PATH = HERE / "ReBot_Arm_RS_sim.csv"
OUTPUT_PATH = HERE / "ReBot_Arm_RS_sim.xml"
MESH_DIR = "../meshes_rs"


def numbers(text, default):
    if not text:
        return default
    return [float(part) for part in text.split()]


def format_numbers(values):
    return " ".join(f"{value:.12g}" for value in values)


def rpy_to_quaternion(rpy):
    roll, pitch, yaw = rpy
    cr, sr = math.cos(roll / 2), math.sin(roll / 2)
    cp, sp = math.cos(pitch / 2), math.sin(pitch / 2)
    cy, sy = math.cos(yaw / 2), math.sin(yaw / 2)
    return [
        cr * cp * cy + sr * sp * sy,
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
    ]


def rotate_inertia(inertia_element, rpy):
    ixx = float(inertia_element.get("ixx"))
    iyy = float(inertia_element.get("iyy"))
    izz = float(inertia_element.get("izz"))
    ixy = float(inertia_element.get("ixy"))
    ixz = float(inertia_element.get("ixz"))
    iyz = float(inertia_element.get("iyz"))
    inertia = [
        [ixx, ixy, ixz],
        [ixy, iyy, iyz],
        [ixz, iyz, izz],
    ]

    roll, pitch, yaw = rpy
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    rotation = [
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp, cp * sr, cp * cr],
    ]
    rotated = [
        [
            sum(
                rotation[row][a] * inertia[a][b] * rotation[column][b]
                for a in range(3)
                for b in range(3)
            )
            for column in range(3)
        ]
        for row in range(3)
    ]
    return [
        rotated[0][0],
        rotated[1][1],
        rotated[2][2],
        rotated[0][1],
        rotated[0][2],
        rotated[1][2],
    ]


def origin_values(element):
    if element is None:
        return [0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]
    return (
        numbers(element.get("xyz"), [0.0, 0.0, 0.0]),
        rpy_to_quaternion(numbers(element.get("rpy"), [0.0, 0.0, 0.0])),
    )


def mesh_basename(filename):
    normalized = filename.replace("\\", "/")
    return PurePosixPath(normalized).name


def csv_mesh_colors():
    colors = {}
    with CSV_PATH.open(encoding="utf-8-sig", newline="") as csv_file:
        for row in csv.DictReader(csv_file):
            basename = mesh_basename(row["Mesh Filename"])
            colors[basename] = [
                float(row[f"Color {channel}"])
                for channel in ("Red", "Green", "Blue", "Alpha")
            ]
    if not colors:
        raise ValueError(f"No mesh colors found in {CSV_PATH}")
    return colors


def main():
    urdf = ET.parse(URDF_PATH).getroot()
    link_elements = {link.get("name"): link for link in urdf.findall("link")}
    joints = urdf.findall("joint")
    incoming = {}
    children = {}
    for joint in joints:
        parent = joint.find("parent").get("link")
        child = joint.find("child").get("link")
        if child in incoming:
            raise ValueError(f"Multiple parent joints found for link {child}")
        incoming[child] = joint
        children.setdefault(parent, []).append(child)

    roots = set(link_elements) - set(incoming)
    if len(roots) != 1:
        raise ValueError(f"Expected one root link, found: {sorted(roots)}")
    root_link = roots.pop()

    mesh_files = {}
    for link in link_elements.values():
        for mesh in link.findall(".//mesh"):
            basename = mesh_basename(mesh.get("filename"))
            previous = mesh_files.get(basename)
            if previous is not None and previous != basename:
                raise ValueError(f"Ambiguous mesh asset name: {basename}")
            mesh_files[basename] = basename
            mesh_path = (HERE / MESH_DIR / basename).resolve()
            if not mesh_path.is_file():
                raise FileNotFoundError(f"Mesh file referenced by URDF is missing: {mesh_path}")

    colors = csv_mesh_colors()
    distinct_colors = {tuple(color) for color in colors.values()}
    if len(distinct_colors) != 1:
        missing = sorted(
            {
                mesh_basename(mesh.get("filename"))
                for link in link_elements.values()
                for mesh in link.findall(".//mesh")
                if mesh_basename(mesh.get("filename")) not in colors
            }
        )
        if missing:
            raise ValueError(
                "CSV has no unambiguous color for these URDF meshes: "
                + ", ".join(missing)
            )
    fallback_color = next(iter(distinct_colors))

    mjcf = ET.Element("mujoco", {"model": urdf.get("name", "robot")})
    ET.SubElement(
        mjcf,
        "compiler",
        {"angle": "radian", "meshdir": MESH_DIR, "autolimits": "true"},
    )
    ET.SubElement(mjcf, "option", {"timestep": "0.002", "integrator": "implicitfast"})

    asset = ET.SubElement(mjcf, "asset")
    for basename in sorted(mesh_files):
        ET.SubElement(asset, "mesh", {"name": Path(basename).stem, "file": basename})

    worldbody = ET.SubElement(mjcf, "worldbody")
    ET.SubElement(
        worldbody,
        "light",
        {"name": "key", "pos": "0 -1 2", "dir": "0 0 -1", "directional": "true"},
    )
    joint_actuators = []

    def add_link_body(parent_body, link_name, is_root=False):
        link = link_elements[link_name]
        body_attrs = {"name": link_name}
        if not is_root:
            joint = incoming[link_name]
            body_pos, body_quat = origin_values(joint.find("origin"))
            body_attrs.update(pos=format_numbers(body_pos), quat=format_numbers(body_quat))
        body = ET.SubElement(parent_body, "body", body_attrs)

        if not is_root:
            joint = incoming[link_name]
            kind = joint.get("type")
            if kind in ("revolute", "continuous", "prismatic"):
                axis = numbers(joint.find("axis").get("xyz"), [1.0, 0.0, 0.0])
                joint_attrs = {
                    "name": joint.get("name"),
                    "type": "slide" if kind == "prismatic" else "hinge",
                    "axis": format_numbers(axis),
                }
                limit = joint.find("limit")
                effort = 0.0
                if limit is not None:
                    effort = float(limit.get("effort", "0"))
                    if kind != "continuous" and limit.get("lower") is not None:
                        joint_attrs["limited"] = "true"
                        joint_attrs["range"] = format_numbers(
                            [float(limit.get("lower")), float(limit.get("upper"))]
                        )
                ET.SubElement(body, "joint", joint_attrs)
                if effort > 0:
                    joint_actuators.append((joint.get("name"), effort))
            elif kind != "fixed":
                raise ValueError(f"Unsupported URDF joint type {kind!r}")

        inertial = link.find("inertial")
        if inertial is not None:
            inertial_origin = inertial.find("origin")
            inertial_pos = numbers(
                inertial_origin.get("xyz") if inertial_origin is not None else None,
                [0.0, 0.0, 0.0],
            )
            inertial_rpy = numbers(
                inertial_origin.get("rpy") if inertial_origin is not None else None,
                [0.0, 0.0, 0.0],
            )
            fullinertia = rotate_inertia(inertial.find("inertia"), inertial_rpy)
            ET.SubElement(
                body,
                "inertial",
                {
                    "pos": format_numbers(inertial_pos),
                    "mass": inertial.find("mass").get("value"),
                    "fullinertia": format_numbers(fullinertia),
                },
            )

        visual_index = 0
        collision_index = 0
        for visual in link.findall("visual"):
            mesh = visual.find("geometry/mesh")
            if mesh is None:
                continue
            basename = mesh_basename(mesh.get("filename"))
            pos, quat = origin_values(visual.find("origin"))
            rgba = colors.get(basename, fallback_color)
            ET.SubElement(
                body,
                "geom",
                {
                    "name": f"{link_name}_visual_{visual_index}",
                    "type": "mesh",
                    "mesh": Path(basename).stem,
                    "pos": format_numbers(pos),
                    "quat": format_numbers(quat),
                    "rgba": format_numbers(rgba),
                    "contype": "0",
                    "conaffinity": "0",
                    "group": "0",
                },
            )
            visual_index += 1

        for collision in link.findall("collision"):
            mesh = collision.find("geometry/mesh")
            if mesh is None:
                continue
            basename = mesh_basename(mesh.get("filename"))
            pos, quat = origin_values(collision.find("origin"))
            ET.SubElement(
                body,
                "geom",
                {
                    "name": f"{link_name}_collision_{collision_index}",
                    "type": "mesh",
                    "mesh": Path(basename).stem,
                    "pos": format_numbers(pos),
                    "quat": format_numbers(quat),
                    "contype": "1",
                    "conaffinity": "1",
                    "group": "3",
                },
            )
            collision_index += 1

        for child_name in children.get(link_name, []):
            add_link_body(body, child_name)

    add_link_body(worldbody, root_link, is_root=True)

    actuator = ET.SubElement(mjcf, "actuator")
    for joint_name, effort in joint_actuators:
        ET.SubElement(
            actuator,
            "motor",
            {
                "name": f"motor_{joint_name}",
                "joint": joint_name,
                "gear": "1",
                "ctrllimited": "true",
                "ctrlrange": format_numbers([-effort, effort]),
                "forcelimited": "true",
                "forcerange": format_numbers([-effort, effort]),
            },
        )

    ET.indent(mjcf, space="  ")
    ET.ElementTree(mjcf).write(OUTPUT_PATH, encoding="utf-8", xml_declaration=True)
    print(f"Wrote {OUTPUT_PATH}")
    print(f"CSV mesh colors: {len(colors)}; motors: {len(joint_actuators)}")
    print(f"RGBA applied to all visual meshes: {format_numbers(fallback_color)}")


if __name__ == "__main__":
    main()
