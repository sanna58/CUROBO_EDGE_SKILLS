"""Parse OpenPLX bundle files into obstacle geometry usable by cuRobo.

This module only extracts what's needed for collision avoidance: each body's
world transform, composed with each of its collision-box geometries, to
produce world-frame obstacle poses. It intentionally has no dependency on
curobo/torch so it can be tested and used standalone.

Quaternion convention note:
    OpenPLX rotations in the source files are assumed to be stored as
    [x, y, z, w] (matching scipy's `Rotation.from_quat` input order).
    This has NOT been confirmed against a non-identity rotation. Before
    trusting this on real assets, parse a file with a genuinely rotated
    body and visually confirm the resulting orientation in Viser matches
    the source. If it's flipped, the fix is swapping the order read out
    of `_parse_vec` for rotations only (see `compose_world_pose`).

Usage:
    from openplx_loader import get_obstacle_cuboid_data

    obstacles = get_obstacle_cuboid_data("box_a.openplx")
    # -> [{"name": "box_a_col_0", "pose": [x,y,z,qw,qx,qy,qz], "dims": [dx,dy,dz]}, ...]
"""

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from scipy.spatial.transform import Rotation as R

_BODY_HEADER_RE = re.compile(r"trait\s+(\w+)Body\s*:")
_POS_RE = re.compile(r"kinematics\.local_transform\.position:\s*\{([^}]+)\}")
_ROT_RE = re.compile(r"kinematics\.local_transform\.rotation:\s*\{([^}]+)\}")
_BOX_RE = re.compile(
    r"is Physics3D\.Geometries\.Box:\s*"
    r"local_transform\.position:\s*\{([^}]+)\}\s*"
    r"local_transform\.rotation:\s*\{([^}]+)\}\s*"
    r"size:\s*\{([^}]+)\}"
)
_CYLINDER_RE = re.compile(
    r"is Physics3D\.Geometries\.Cylinder:\s*"
    r"local_transform\.position:\s*\{([^}]+)\}\s*"
    r"local_transform\.rotation:\s*\{([^}]+)\}\s*"
    r"radius:\s*([\d.eE+-]+)\s*"
    r"height:\s*([\d.eE+-]+)"
)
_IMPORT_RE = re.compile(r'import\s+@"([^"]+)"\s+as\s+([\w.]+)')
# Tolerant of an optional intervening line (e.g. `material_override: ...`)
# between the "is <alias>" header and its transform fields.
_VISUAL_RE = re.compile(
    r"is (ExportedMeshes\.[\w.]+)[^\n]*:\s*"
    r"(?:.*\n\s*)*?"
    r"local_transform\.position:\s*\{([^}]+)\}\s*"
    r"local_transform\.rotation:\s*\{([^}]+)\}\s*"
    r"scale:\s*\{([^}]+)\}"
)


@dataclass
class CollisionBox:
    local_pos: List[float]
    local_rot: List[float]  # [x, y, z, w] as stored in the file
    size: List[float]


@dataclass
class CollisionCylinder:
    local_pos: List[float]
    local_rot: List[float]  # [x, y, z, w] as stored in the file
    radius: float
    height: float


@dataclass
class ParsedBody:
    name: str
    world_pos: List[float]
    world_rot: List[float]  # [x, y, z, w] as stored in the file
    collision_boxes: List[CollisionBox] = field(default_factory=list)
    collision_cylinders: List[CollisionCylinder] = field(default_factory=list)
    mesh_path: str = None
    mesh_local_pos: List[float] = None
    mesh_local_rot: List[float] = None  # [x, y, z, w] as stored in the file
    mesh_scale: List[float] = None


def _parse_vec(s: str) -> List[float]:
    return [float(x) for x in s.strip().split(",")]


def _split_body_blocks(text: str) -> List[Tuple[str, str]]:
    """Split file text into (body_name, block_text) chunks, one per
    `trait <Name>Body:` header, so multiple bodies in one file don't
    get their fields mixed up."""
    headers = list(_BODY_HEADER_RE.finditer(text))
    blocks = []
    for i, m in enumerate(headers):
        name = m.group(1)
        start = m.end()
        end = headers[i + 1].start() if i + 1 < len(headers) else len(text)
        blocks.append((name, text[start:end]))
    return blocks


def parse_openplx_file(path: str) -> List[ParsedBody]:
    """Parse an OpenPLX bundle file into a list of ParsedBody objects.

    Blocks without a recognizable position/rotation pair are skipped
    (e.g. material or collision-group definitions), rather than raising,
    so a file with extra declarations around the body doesn't break parsing.

    Each body's collision boxes and visual mesh (if any) are kept as LOCAL
    offsets relative to the body, not pre-composed world poses — this is
    what lets a caller move the body (e.g. via a dragged control frame) and
    recompute both the collision and visual world poses on the fly.
    """
    text = Path(path).read_text()
    mesh_imports = {alias: fname for fname, alias in _IMPORT_RE.findall(text)}
    base_dir = Path(path).parent

    bodies = []
    for name, block in _split_body_blocks(text):
        pos_match = _POS_RE.search(block)
        rot_match = _ROT_RE.search(block)
        if not pos_match or not rot_match:
            continue

        world_pos = _parse_vec(pos_match.group(1))
        world_rot = _parse_vec(rot_match.group(1))

        boxes = [
            CollisionBox(
                local_pos=_parse_vec(m.group(1)),
                local_rot=_parse_vec(m.group(2)),
                size=_parse_vec(m.group(3)),
            )
            for m in _BOX_RE.finditer(block)
        ]
        cylinders = [
            CollisionCylinder(
                local_pos=_parse_vec(m.group(1)),
                local_rot=_parse_vec(m.group(2)),
                radius=float(m.group(3)),
                height=float(m.group(4)),
            )
            for m in _CYLINDER_RE.finditer(block)
        ]

        body = ParsedBody(
            name=name, world_pos=world_pos, world_rot=world_rot,
            collision_boxes=boxes, collision_cylinders=cylinders,
        )

        vm = _VISUAL_RE.search(block)
        if vm:
            alias, local_pos_s, local_rot_s, scale_s = vm.groups()
            mesh_file = mesh_imports.get(alias)
            if mesh_file is not None:
                body.mesh_path = str((base_dir / mesh_file).resolve())
                body.mesh_local_pos = _parse_vec(local_pos_s)
                body.mesh_local_rot = _parse_vec(local_rot_s)
                body.mesh_scale = _parse_vec(scale_s)

        bodies.append(body)
    return bodies


def compose_world_pose(
    body_pos: List[float],
    body_rot_xyzw: List[float],
    local_pos: List[float],
    local_rot_xyzw: List[float],
) -> Tuple[List[float], List[float]]:
    """Compose a body's world transform (in OpenPLX's raw xyzw convention)
    with a local offset. Returns (position, quaternion) with the quaternion
    reordered to cuRobo's wxyz convention.

    Use this only for OpenPLX-sourced inputs. For composing two poses that
    are already in cuRobo's wxyz convention (e.g. a live control frame's
    pose with a stored local offset), use `compose_pose_wxyz` instead.
    """
    r_body = R.from_quat(body_rot_xyzw)
    r_local = R.from_quat(local_rot_xyzw)

    world_pos = np.array(body_pos) + r_body.apply(local_pos)
    world_rot = r_body * r_local
    qx, qy, qz, qw = world_rot.as_quat()
    return world_pos.tolist(), [qw, qx, qy, qz]


def compose_pose_wxyz(
    parent_pos: List[float],
    parent_quat_wxyz: List[float],
    local_pos: List[float],
    local_quat_wxyz: List[float],
) -> Tuple[List[float], List[float]]:
    """Compose two poses that are both already in cuRobo's [x,y,z] /
    [qw,qx,qy,qz] convention. Use this to recompute a collision box's or
    visual mesh's world pose from a LIVE control-frame pose (e.g. after a
    drag), given its fixed local offset from that frame.

    Returns (world position [x,y,z], world quaternion [qw,qx,qy,qz]).
    """
    def _wxyz_to_xyzw(q):
        w, x, y, z = q
        return [x, y, z, w]

    def _xyzw_to_wxyz(q):
        x, y, z, w = q
        return [w, x, y, z]

    r_parent = R.from_quat(_wxyz_to_xyzw(parent_quat_wxyz))
    r_local = R.from_quat(_wxyz_to_xyzw(local_quat_wxyz))
    world_pos = np.array(parent_pos) + r_parent.apply(local_pos)
    world_rot = r_parent * r_local
    return world_pos.tolist(), _xyzw_to_wxyz(world_rot.as_quat())


def get_obstacle_collision_data(path: str) -> List[Dict]:
    """Like get_obstacle_cuboid_data, but includes cylinders too.

    Returns one dict per collision shape:
        box:      {"kind": "box", "name": str, "pose": [...], "dims": [dx,dy,dz]}
        cylinder: {"kind": "cylinder", "name": str, "pose": [...], "radius": float, "height": float}

    Use this instead of get_obstacle_cuboid_data for any part that may have
    cylinder collision geometry (get_obstacle_cuboid_data only ever returns
    boxes, so cylinders would silently be missing from the collision world).
    """
    results = []
    for body in parse_openplx_file(path):
        for i, box in enumerate(body.collision_boxes):
            world_pos, world_quat = compose_world_pose(
                body.world_pos, body.world_rot, box.local_pos, box.local_rot
            )
            results.append({
                "kind": "box",
                "name": f"{body.name}_col_{i}",
                "pose": world_pos + world_quat,
                "dims": box.size,
            })
        for i, cyl in enumerate(body.collision_cylinders):
            world_pos, world_quat = compose_world_pose(
                body.world_pos, body.world_rot, cyl.local_pos, cyl.local_rot
            )
            results.append({
                "kind": "cylinder",
                "name": f"{body.name}_cyl_{i}",
                "pose": world_pos + world_quat,
                "radius": cyl.radius,
                "height": cyl.height,
            })
    return results


def get_obstacle_cuboid_data(path: str) -> List[Dict]:
    """High-level entry point.

    Parses an OpenPLX file and returns one dict per collision box, ready to
    build a curobo.scene.Cuboid from:

        {"name": str, "pose": [x, y, z, qw, qx, qy, qz], "dims": [dx, dy, dz]}

    A body with no collision-box geometries contributes nothing (nothing to
    avoid colliding with). A body with multiple collision boxes contributes
    one entry per box, named "<body>_col_<index>".
    """
    results = []
    for body in parse_openplx_file(path):
        for i, box in enumerate(body.collision_boxes):
            world_pos, world_quat = compose_world_pose(
                body.world_pos, body.world_rot, box.local_pos, box.local_rot
            )
            results.append({
                "name": f"{body.name}_col_{i}",
                "pose": world_pos + world_quat,
                "dims": box.size,
            })
    return results


def get_visual_mesh_data(path: str) -> List[Dict]:
    """Parse a body's referenced .obj mesh and its world pose, for display only.

    Returns one dict per body that has a resolvable visual mesh:
        {"body_name": str, "mesh_path": str (absolute), "pose": [x,y,z,qw,qx,qy,qz], "scale": [sx,sy,sz]}

    A body with no matching visual block, or an alias that doesn't resolve to
    an `import @"...` statement, is silently skipped — this is a cosmetic
    lookup, so a missing visual shouldn't break obstacle loading.
    """
    text = Path(path).read_text()
    mesh_imports = {alias: fname for fname, alias in _IMPORT_RE.findall(text)}
    base_dir = Path(path).parent

    results = []
    for body_name, block in _split_body_blocks(text):
        pos_match = _POS_RE.search(block)
        rot_match = _ROT_RE.search(block)
        if not pos_match or not rot_match:
            continue

        vm = _VISUAL_RE.search(block)
        if not vm:
            continue
        alias, local_pos_s, local_rot_s, scale_s = vm.groups()
        mesh_file = mesh_imports.get(alias)
        if mesh_file is None:
            continue

        body_pos = _parse_vec(pos_match.group(1))
        body_rot = _parse_vec(rot_match.group(1))
        local_pos = _parse_vec(local_pos_s)
        local_rot = _parse_vec(local_rot_s)
        scale = _parse_vec(scale_s)

        world_pos, world_quat = compose_world_pose(body_pos, body_rot, local_pos, local_rot)
        results.append({
            "body_name": body_name,
            "mesh_path": str((base_dir / mesh_file).resolve()),
            "pose": world_pos + world_quat,
            "scale": scale,
        })
    return results


def get_obstacle_cuboid_data_from_dir(directory: str, pattern: str = "*.openplx") -> List[Dict]:
    """Convenience wrapper: parse every matching file in a directory and
    concatenate their obstacle data. Useful for loading a whole scene's
    worth of parts in one call."""
    all_obstacles = []
    for file_path in sorted(Path(directory).glob(pattern)):
        all_obstacles.extend(get_obstacle_cuboid_data(str(file_path)))
    return all_obstacles


if __name__ == "__main__":
    path = "/home/omniverse/curobo/WARA Assets/box_b/box_b.openplx"

    print("-- collision boxes --")
    for obstacle in get_obstacle_cuboid_data(path):
        print(obstacle)

    print("-- collision cylinders --")
    for obstacle in get_obstacle_collision_data(path):
        print(obstacle)

    print("-- visual meshes --")
    for visual in get_visual_mesh_data(path):
        print(visual)