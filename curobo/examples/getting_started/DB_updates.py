"""
DB_updates.py - schema + data for the manipulation tables in the WARA database.

This file is the single source of truth for these tables:
    assets  -> TABLE "Assets_library"  : library of parts / drop zone (spawn poses, openplx paths)
    vision  -> TABLE "vision"          : objects seen by the camera (pose + point cloud)

For each table there are three things to edit below:
    *_SCHEMA   -> which columns the table has
    *_ROWS     -> which rows the table starts with
    *_TABLE    -> the table's name in the database

Edit them, then run this file to bring the database in line:

    python DB_updates.py                         # sync ALL tables
    python DB_updates.py vision                  # sync only the vision table   (or: assets)
    python DB_updates.py sync --dry-run          # show what WOULD change, write nothing
    python DB_updates.py sync --prune            # also DELETE rows that are in the DB but not in *_ROWS
    python DB_updates.py sync --prune-columns    # also DROP columns that are in the DB but not in *_SCHEMA
    python DB_updates.py sync --keep-poses       # don't overwrite x,y,z,qw,qx,qy,qz of rows that already exist
    python DB_updates.py sync --reset-runtime    # ALSO overwrite runtime columns (see RUNTIME_COLS) of existing rows
    python DB_updates.py list                    # print the tables
    python DB_updates.py assets rename OLD NEW   # rename a ROW's key (part name / object_id); then edit *_ROWS too
    python DB_updates.py rename-table OLD NEW    # rename a whole TABLE; then edit the *_TABLE constant below

Runtime columns: the vision table is filled by the camera while the system runs. A normal sync only
inserts missing rows there and never overwrites the pose / point cloud of rows that already exist
(unless you pass --reset-runtime). Be careful with --prune on the vision table: it deletes camera rows
that are not listed in VISION_ROWS.

Adding a column:  add it to *_SCHEMA (with a DEFAULT if it is NOT NULL, so existing rows are filled),
                  optionally add it to the *_ROW_DEFAULTS and/or to entries in *_ROWS, then run sync.
Changing a value: edit *_ROWS, run sync.
Changing a column's TYPE is not automatic (sync only warns) - do that by hand with ALTER TABLE.

NOTE on names: table/column names are quoted, so case matters in plain SQL. "Assets_library" must be written
with quotes and exact case in psql; lowercase names (e.g. "assets_library") avoid that.

In the main script (read-only use, does NOT sync):
    from DB_updates import PartsDB, VisionDB
    parts = PartsDB()
    for p in parts.list_parts(role="part"):
        add_movable_openplx_part(p["openplx_path"], p["pos"], p["quat"])
    vision = VisionDB()
    vision.list_objects(name="part_b")                    # all detections of part_b
    vision.set_pose(1, [0.5, 0.1, 0.2], [0, 1, 0, 0])     # camera writes the pose
    vision.set_point_cloud(1, {"points": [[...], ...]})
"""

from __future__ import annotations

import copy
import sys
from dataclasses import dataclass, field
from typing import Optional, Sequence

from psycopg import sql

from wara_db import WaraDB
from wara_tables import Tables

POSE_COLS = ["x", "y", "z", "qw", "qx", "qy", "qz"]


@dataclass
class TableSpec:
    key: str                      # short name used on the command line
    table: str                    # real table name in the database
    primary_key: str
    schema: dict                  # column -> raw SQL type
    rows: list                    # desired rows (pos=[x,y,z] / quat=[qw,qx,qy,qz] allowed)
    row_defaults: dict = field(default_factory=dict)
    runtime_cols: list = field(default_factory=list)   # columns written at runtime, not by sync


# ============================================================================
# TABLE 1: assets  (library of parts)
# ============================================================================
ASSETS_TABLE = "Assets_library"

ASSETS_SCHEMA = {
    "name": "text NOT NULL",
    "role": "text NOT NULL DEFAULT 'part'",          # part | drop_zone | obstacle
    "openplx_path": "text",
    "x": "double precision NOT NULL DEFAULT 0",
    "y": "double precision NOT NULL DEFAULT 0",
    "z": "double precision NOT NULL DEFAULT 0",
    "qw": "double precision NOT NULL DEFAULT 1",
    "qx": "double precision NOT NULL DEFAULT 0",
    "qy": "double precision NOT NULL DEFAULT 0",
    "qz": "double precision NOT NULL DEFAULT 0",
    "dims": "double precision[]",                    # [dx, dy, dz] for cuboids
    "enabled": "boolean NOT NULL DEFAULT true",
    "extras": "jsonb NOT NULL DEFAULT '{}'",
    "updated_at": "timestamptz NOT NULL DEFAULT now()",
}

# Used when an entry doesn't mention a column (leaving out "enabled" means enabled=True).
ASSETS_ROW_DEFAULTS = {
    "role": "part",
    "openplx_path": None,
    "dims": None,
    "enabled": True,
    "extras": {},
}

ASSETS_ROWS = [
    {
        "name": "rack_a",
        "role": "static_part",
        "openplx_path": "WARA Assets/rack_a/rack_a.openplx",
        "pos": [1.25, 0.0, -0.5],
        "quat": [1.0, 0.0, 0.0, 0.0],  # wxyz
    },
    {
        "name": "Liu_frame",
        "role": "static_part",
        "openplx_path": "WARA Assets/Liu_frame/Liu_frame.openplx",
        "pos": [0.0, 1.4, -0.8],
        "quat": [0.7071068, 0.0, 0.0, 0.7071068],  # wxyz
    },
    {
        "name": "box_a",
        "role": "box_part",
        "openplx_path": "WARA Assets/box_a/box_a.openplx",
        "pos": [1.25, -0.25, 0.125],
        "quat": [0.7071068, 0.0, 0.0, 0.7071068],
    },
    {
        "name": "box_b",
        "role": "box_part",
        "openplx_path": "WARA Assets/box_b/box_b.openplx",
        "pos": [1.25, 0.25, 0.125],
        "quat": [0.7071068, 0.0, 0.0, 0.7071068],
    },
    {
        "name": "LiU_blue",
        "role": "box_part",
        "openplx_path": "WARA Assets/LiU_blue/LiU_blue.openplx",
        "pos": [1.25, -0.25, 0.125],
        "quat": [0.0, 0.0, 0.0, 1.0],
    },
    {
        "name": "LiU_white",
        "role": "box_part",
        "openplx_path": "WARA Assets/LiU_white/LiU_white.openplx",
        "pos": [1.25, -0.25, 0.125],
        "quat": [0.0, 0.0, 0.0, 1.0],
    },
    {
        "name": "Husqvarna",
        "role": "box_part",
        "openplx_path": "WARA Assets/Husqvarna/Husqvarna.openplx",
        "pos": [1.25, -0.25, 0.125],
        "quat": [0.0, 0.0, 0.0, 1.0],
    },
    {
        "name": "part_a",
        "role": "part",
        "openplx_path": "WARA Assets/part_a/part_a.openplx",
        "pos": [0.6, 0.0, 0.3],
        "quat": [0.0, 1.0, 0.0, 0.0],
        "enabled": False,
    },
    {
        "name": "part_b",
        "role": "part",
        "openplx_path": "WARA Assets/part_b/part_b.openplx",
        "pos": [0.65, 0.0, 0.2],
        "quat": [0.0, 1.0, 0.0, 0.0],
        "enabled": True,
    },
    # {
    #     "name": "part_c",
    #     "role": "part",
    #     "openplx_path": "WARA Assets/part_c/part_c.openplx",
    #     "pos": [0.6, 0.0, 0.3],
    #     "quat": [0.0, 1.0, 0.0, 0.0],
    #     "enabled": False,
    # },
    {
        "name": "part_d",
        "role": "part",
        "openplx_path": "WARA Assets/part_d/part_d.openplx",
        "pos": [0.6, 0.0, 0.3],
        "quat": [0.0, 1.0, 0.0, 0.0],
        "enabled": False,
    },
    # {
    #     "name": "part_e",
    #     "role": "part",
    #     "openplx_path": "WARA Assets/part_e/part_e.openplx",
    #     "pos": [0.6, 0.0, 0.3],
    #     "quat": [0.0, 1.0, 0.0, 0.0],
    #     "enabled": False,
    # },
    {
        "name": "drop_zone",
        "role": "drop_zone",
        "openplx_path": "WARA Assets/box_b/box_b.openplx",
        "pos": [-0.977, 0.115, 0.0],
        "quat": [1.0, 0.0, 0.0, 0.0],
        "dims": [0.05, 0.05, 0.05],
        "extras": {"color": [0.9, 0.6, 0.1, 0.4]},
    },
    {
        "name": "part_a_box",
        "role": "box_part",
        "openplx_path": "WARA Assets/LiU_blue/LiU_blue.openplx",
        "pos": [1.25, -0.25, 0.125],
        "quat": [0.7071068, 0.0, 0.0, 0.7071068],
    },

    {
        "name": "part_b_box",
        "role": "box_part",
        "openplx_path": "WARA Assets/box_b/box_b_card.openplx",
        "pos": [1.25, -0.25, 0.125],
        "quat": [1, 0.0, 0.0, 0.0],
    },
    {
        "name": "part_c_box",
        "role": "box_part",
        "openplx_path": "WARA Assets/box_a/box_a.openplx",
        "pos": [1.25, -0.25, 0.125],
        "quat": [0.7071068, 0.0, 0.0, 0.7071068],
    },

    {
        "name": "part_d_box",
        "role": "box_part",
        "openplx_path": "WARA Assets/box_a/box_a.openplx",
        "pos": [1.25, -0.25, 0.125],
        "quat": [0.7071068, 0.0, 0.0, 0.7071068],
    },
    {
        "name": "part_e_box",
        "role": "box_part",
        "openplx_path": "WARA Assets/box_a/box_a.openplx",
        "pos": [1.25, -0.25, 0.125],
        "quat": [0.7071068, 0.0, 0.0, 0.7071068],
    },
]

# ============================================================================
# TABLE 2: vision  (objects detected by the camera)
# ============================================================================
VISION_TABLE = "vision"

VISION_SCHEMA = {
    "object_id": "integer NOT NULL",
    "name": "text NOT NULL",
    "x": "double precision",        # NULL until the detection fills it in
    "y": "double precision",
    "z": "double precision",
    "qw": "double precision",
    "qx": "double precision",
    "qy": "double precision",
    "qz": "double precision",
    "point_cloud": "jsonb NOT NULL DEFAULT '{}'",
    "updated_at": "timestamptz NOT NULL DEFAULT now()",
}

VISION_ROW_DEFAULTS = {
    "point_cloud": {},
}

VISION_ROWS = [
    {"object_id": 1, "name": "part_b", "pos": [0.85, 0.25, 0.2], "quat": [0, 1, 0, 0], "point_cloud": {}},
    {"object_id": 2, "name": "part_c", "pos": [0.85, 0.25, 0.2], "quat": [0, 1, 0, 0], "point_cloud": {}},
    {"object_id": 3, "name": "part_b", "pos": [0.85, 0.25, 0.2], "quat": [0, 1, 0, 0], "point_cloud": {}},
]

# ============================================================================
# TABLE 3: Home_positions  (Home positions for different boxes)
# ============================================================================
HOME_POSITIONS_TABLE = "home_positions"

HOME_POSITIONS_SCHEMA = {
    "name": "text NOT NULL",             # part name
    "J1": "double precision NOT NULL",   # shoulder_pan_joint
    "J2": "double precision NOT NULL",   # shoulder_lift_joint
    "J3": "double precision NOT NULL",   # elbow_joint
    "J4": "double precision NOT NULL",   # wrist_1_joint
    "J5": "double precision NOT NULL",   # wrist_2_joint
    "J6": "double precision NOT NULL",   # wrist_3_joint
    "J7": "double precision NOT NULL DEFAULT 0.025",   # gripper opening, as in HOME_JOINTS_UR
    "updated_at": "timestamptz NOT NULL DEFAULT now()",
}

HOME_POSITIONS_ROW_DEFAULTS = {
    "J7": 0.025,
}

HOME_POSITIONS_ROWS = [
    {"name": "part_a", "J1": -137.80, "J2": -109.33, "J3": -58.01, "J4": -101.88, "J5": 90.56, "J6": 191.97, "J7": 0.0250},
    {"name": "part_b", "J1": -137.80, "J2": -109.33, "J3": -58.01, "J4": -101.88, "J5": 90.56, "J6": 191.97, "J7": 0.0250},
    {"name": "part_c", "J1": -137.80, "J2": -109.33, "J3": -58.01, "J4": -101.88, "J5": 90.56, "J6": 191.97, "J7": 0.0250},
    {"name": "part_d", "J1": -137.80, "J2": -109.33, "J3": -58.01, "J4": -101.88, "J5": 90.56, "J6": 191.97, "J7": 0.0250},
    {"name": "part_e", "J1": -137.80, "J2": -109.33, "J3": -58.01, "J4": -101.88, "J5": 90.56, "J6": 191.97, "J7": 0.0250},
    {"name": "table_top", "J1": -137.80, "J2": -109.33, "J3": -58.01, "J4": -101.88, "J5": -90.56, "J6": 191.97, "J7": 0.0250},
    {"name": "part_a_bin_pull", "J1": -95.59, "J2": -106.16, "J3": -153.86, "J4": 52.25, "J5": -239.55, "J6": 161.09, "J7": 0.0250},
    {"name": "part_b_bin_pull", "J1": -95.59, "J2": -106.16, "J3": -153.86, "J4": 52.25, "J5": -239.55, "J6": 161.09, "J7": 0.0250},
    {"name": "drop_zone", "J1": 4.28, "J2": -121.98, "J3": -77.33, "J4": -70.75, "J5": 90.40, "J6": 150.21, "J7": 0.0250},
]
# ============================================================================
# Registry
# ============================================================================
ASSETS_SPEC = TableSpec("assets", ASSETS_TABLE, "name", ASSETS_SCHEMA, ASSETS_ROWS, ASSETS_ROW_DEFAULTS)
VISION_SPEC = TableSpec("vision", VISION_TABLE, "object_id", VISION_SCHEMA, VISION_ROWS, VISION_ROW_DEFAULTS,
                        runtime_cols=POSE_COLS + ["point_cloud"])
HOME_POSITIONS_SPEC = TableSpec("home_positions", HOME_POSITIONS_TABLE, "name",
                                HOME_POSITIONS_SCHEMA, HOME_POSITIONS_ROWS, HOME_POSITIONS_ROW_DEFAULTS)
SPECS = {s.key: s for s in (ASSETS_SPEC, VISION_SPEC, HOME_POSITIONS_SPEC)}

# Backwards-compatible names used by older code
TABLE, PRIMARY_KEY, SCHEMA = ASSETS_TABLE, "name", ASSETS_SCHEMA
DEFAULT_PARTS, ROW_DEFAULTS = ASSETS_ROWS, ASSETS_ROW_DEFAULTS


def _normalize(spec: TableSpec, entry: dict) -> dict:
    """Turn an entry from *_ROWS into a dict of real column values."""
    row = dict(entry)
    if "pos" in row:
        row.update(zip(("x", "y", "z"), map(float, row.pop("pos"))))
    if "quat" in row:
        row.update(zip(("qw", "qx", "qy", "qz"), map(float, row.pop("quat"))))
    if row.get("dims") is not None:
        row["dims"] = [float(v) for v in row["dims"]]
    unknown = [k for k in row if k not in spec.schema]
    if unknown:
        raise ValueError(f"Row {entry.get(spec.primary_key)!r} of '{spec.table}' uses column(s) {unknown} "
                         f"that are not in its schema")
    for k, v in spec.row_defaults.items():
        row.setdefault(k, copy.deepcopy(v))
    if spec.primary_key not in row:
        raise ValueError(f"A row of '{spec.table}' has no '{spec.primary_key}': {entry}")
    return row


class TableManager:
    """Schema/data sync + basic row access for one table described by a TableSpec."""

    def __init__(self, spec: TableSpec, db: Optional[WaraDB] = None, create: bool = True):
        self.spec = spec
        self.db = db or WaraDB()
        self.t = Tables(self.db)
        if create:
            self.ensure_table()

    @property
    def table(self) -> str:
        return self.spec.table

    # ------------------------------------------------------------ schema
    def _exists(self) -> bool:
        return self.table in self.db.tables()

    def ensure_table(self) -> None:
        """Create the table if missing and add any columns that the schema has but the DB doesn't."""
        self.db.create_table(self.table, self.spec.schema, primary_key=self.spec.primary_key)
        self.sync_columns()

    def sync_columns(self, prune: bool = False, dry_run: bool = False) -> None:
        existing = {r["column_name"]: r["data_type"] for r in self.db.describe(self.table)}
        for col, typ in self.spec.schema.items():
            if col not in existing:
                print(f"  + column  {col}  ({typ})")
                if not dry_run:
                    self.db.execute(sql.SQL("ALTER TABLE {} ADD COLUMN IF NOT EXISTS {} {}").format(
                        sql.Identifier(self.table), sql.Identifier(col), sql.SQL(typ)))
        for col in existing:
            if col not in self.spec.schema:
                if prune:
                    print(f"  - column  {col}  (dropped)")
                    if not dry_run:
                        self.db.execute(sql.SQL("ALTER TABLE {} DROP COLUMN {}").format(
                            sql.Identifier(self.table), sql.Identifier(col)))
                else:
                    print(f"  ! column '{col}' is in the DB but not in the schema (use --prune-columns to drop it)")
        if not dry_run:
            self.t.columns(self.table, refresh=True)

    # ------------------------------------------------------------ sync rows
    def sync(self, prune: bool = False, prune_columns: bool = False, keep_poses: bool = False,
             reset_runtime: bool = False, dry_run: bool = False) -> None:
        """Make the table match the schema + rows of its spec."""
        spec, pk = self.spec, self.spec.primary_key
        print(f"Syncing '{self.table}'" + ("  [DRY RUN]" if dry_run else ""))

        keys = [r[pk] for r in spec.rows]
        if len(keys) != len(set(keys)):
            raise ValueError(f"Duplicate '{pk}' values in the rows of '{self.table}'")

        table_exists = self._exists()
        if not table_exists:
            print(f"  + table   {self.table}")
        if not dry_run:
            self.db.create_table(self.table, spec.schema, primary_key=pk)
        if table_exists or not dry_run:
            self.sync_columns(prune=prune_columns, dry_run=dry_run)

        skip = set()
        if keep_poses:
            skip |= set(POSE_COLS)
        if not reset_runtime:
            skip |= set(spec.runtime_cols)

        counts = {"inserted": 0, "updated": 0, "unchanged": 0, "deleted": 0}
        for entry in spec.rows:
            desired = _normalize(spec, entry)
            current = self.t.get(self.table, {pk: desired[pk]}) if table_exists or not dry_run else None
            if current is None:
                print(f"  + row     {desired[pk]}")
                counts["inserted"] += 1
                if not dry_run:
                    self.t.insert(self.table, desired, returning=None)
                continue
            changed = {k: v for k, v in desired.items()
                       if k != pk and k not in skip and current.get(k) != v}
            if not changed:
                counts["unchanged"] += 1
                continue
            diff = ", ".join(f"{k}: {current.get(k)!r} -> {v!r}" for k, v in changed.items())
            print(f"  ~ row     {desired[pk]}  ({diff})")
            counts["updated"] += 1
            if not dry_run:
                self.t.update(self.table, {**changed, "updated_at": self.db.now()}, {pk: desired[pk]})

        if table_exists:
            in_db = {r[pk] for r in self.t.select(self.table, columns=[pk])}
            for key in sorted(in_db - set(keys)):
                if prune:
                    print(f"  - row     {key}  (deleted)")
                    counts["deleted"] += 1
                    if not dry_run:
                        self.t.delete(self.table, {pk: key})
                else:
                    print(f"  ! row '{key}' is in the DB but not in the rows list (use --prune to delete it)")

        print("Done: " + ", ".join(f"{v} {k}" for k, v in counts.items()))

    # ------------------------------------------------------------ write (runtime)
    def upsert_row(self, **columns) -> None:
        """Insert/update one row. Accepts pos=/quat= and any schema column; the primary key is required."""
        row = _normalize(self.spec, columns)
        row["updated_at"] = self.db.now()
        self.t.upsert(self.table, row, conflict=[self.spec.primary_key])

    def set_pose(self, key, pos: Sequence[float], quat: Optional[Sequence[float]] = None) -> int:
        values = dict(zip(("x", "y", "z"), map(float, pos)))
        if quat is not None:
            values.update(zip(("qw", "qx", "qy", "qz"), map(float, quat)))
        return self.t.update(self.table, {**values, "updated_at": self.db.now()},
                             {self.spec.primary_key: key})

    def delete_row(self, key) -> int:
        return self.t.delete(self.table, {self.spec.primary_key: key})

    def rename_row(self, old, new) -> int:
        """Change a row's key (part name / object_id). Also change it in the rows list, or the next
        sync will re-create the old one."""
        pk = self.spec.primary_key
        if self.t.exists(self.table, {pk: new}):
            raise ValueError(f"A row with {pk}={new!r} already exists")
        return self.t.update(self.table, {pk: new, "updated_at": self.db.now()}, {pk: old})

    # ------------------------------------------------------------ read
    @staticmethod
    def _shape(row: dict) -> dict:
        """Add convenient 'pos' / 'quat' / 'pose' lists if the row has a pose."""
        if all(k in row for k in POSE_COLS):
            row["pos"] = [row["x"], row["y"], row["z"]]
            row["quat"] = [row["qw"], row["qx"], row["qy"], row["qz"]]
            row["pose"] = row["pos"] + row["quat"]
        return row

    def get_row(self, key) -> Optional[dict]:
        row = self.t.get(self.table, {self.spec.primary_key: key})
        return self._shape(row) if row else None

    def list_rows(self, where: Optional[dict] = None) -> list[dict]:
        rows = self.t.select(self.table, where=where, order_by=self.spec.primary_key)
        return [self._shape(r) for r in rows]

    def close(self) -> None:
        self.db.close()


class PartsDB(TableManager):
    """The 'assets' table (library of parts)."""

    def __init__(self, db: Optional[WaraDB] = None, create: bool = True):
        super().__init__(ASSETS_SPEC, db=db, create=create)

    def upsert_part(self, name: str, pos: Sequence[float], quat: Sequence[float] = (1.0, 0.0, 0.0, 0.0),
                    **columns) -> None:
        self.upsert_row(name=name, pos=pos, quat=quat, **columns)

    def set_enabled(self, name: str, enabled: bool) -> int:
        return self.t.update(self.table, {"enabled": enabled, "updated_at": self.db.now()}, {"name": name})

    def delete_part(self, name: str) -> int:
        return self.delete_row(name)

    def rename_part(self, old: str, new: str) -> int:
        return self.rename_row(old, new)

    def get_part(self, name: str) -> Optional[dict]:
        return self.get_row(name)

    def list_parts(self, role: Optional[str] = None, enabled_only: bool = True) -> list[dict]:
        where: dict = {}
        if role:
            where["role"] = role
        if enabled_only:
            where["enabled"] = True
        return self.list_rows(where)


class VisionDB(TableManager):
    """The 'vision' table (camera detections)."""

    def __init__(self, db: Optional[WaraDB] = None, create: bool = True):
        super().__init__(VISION_SPEC, db=db, create=create)

    def upsert_object(self, object_id: int, name: str, pos: Sequence[float],
                      quat: Sequence[float] = (1.0, 0.0, 0.0, 0.0), point_cloud: Optional[dict] = None) -> None:
        cols = {"point_cloud": point_cloud} if point_cloud is not None else {}
        self.upsert_row(object_id=object_id, name=name, pos=pos, quat=quat, **cols)

    def set_point_cloud(self, object_id: int, point_cloud: dict) -> int:
        return self.t.update(self.table, {"point_cloud": point_cloud, "updated_at": self.db.now()},
                             {"object_id": object_id})

    def get_object(self, object_id: int) -> Optional[dict]:
        return self.get_row(object_id)

    def list_objects(self, name: Optional[str] = None) -> list[dict]:
        return self.list_rows({"name": name} if name else None)

class HomePositionsDB(TableManager):
    """The 'home_positions' table (joint configurations per part/box)."""

    def __init__(self, db: Optional[WaraDB] = None, create: bool = True):
        super().__init__(HOME_POSITIONS_SPEC, db=db, create=create)

    def get_joints(self, name: str, radians: bool = True) -> Optional[list]:
        """[J1..J7] for `name`. Values are stored in degrees (J7 is the gripper opening and is not converted)."""
        row = self.t.get(self.table, {"name": name})
        if row is None:
            return None
        j = [float(row[f"J{i}"]) for i in range(1, 8)]
        if radians:
            j[:6] = [v * 3.141592653589793 / 180.0 for v in j[:6]]
        return j
    
# ----------------------------------------------------------------------------
USAGE = ("Usage: python DB_updates.py [assets|vision] [sync|list|rename OLD NEW] "
         "[--dry-run] [--prune] [--prune-columns] [--keep-poses] [--reset-runtime]\n"
         "       python DB_updates.py rename-table OLD_TABLE NEW_TABLE")


def _print_rows(mgr: TableManager) -> None:
    pk = mgr.spec.primary_key
    print(f"\n[{mgr.table}]")
    for r in mgr.list_rows():
        label = str(r[pk]) if pk == "name" else f"{r[pk]} {r.get('name', '')}"
        if "pos" in r:
            extra = f" enabled={r['enabled']}" if "enabled" in r else ""
            print(f"{label:16}{extra} pos={r['pos']} quat={r['quat']}")
        else:
            joints = [r[f"J{i}"] for i in range(1, 8)]
            print(f"{label:16} joints={joints}")


if __name__ == "__main__":
    args = sys.argv[1:]
    flags = {a for a in args if a.startswith("--")}
    words = [a for a in args if not a.startswith("--")]
    known = {"--dry-run", "--prune", "--prune-columns", "--keep-poses", "--reset-runtime"}
    if flags - known:
        sys.exit(f"Unknown flag(s): {sorted(flags - known)}. Known: {sorted(known)}")

    targets = list(SPECS.values())
    if words and words[0] in SPECS:
        targets = [SPECS[words[0]]]
        words = words[1:]
    cmd, rest = (words[0], words[1:]) if words else ("sync", [])

    if cmd == "rename-table":
        if len(rest) != 2:
            sys.exit("Usage: python DB_updates.py rename-table OLD_TABLE NEW_TABLE")
        db = WaraDB()
        Tables(db).rename_table(*rest)
        print(f"Table renamed: {rest[0]} -> {rest[1]}")
        print(f'NOW edit DB_updates.py: set the matching constant (ASSETS_TABLE / VISION_TABLE) to "{rest[1]}"')
        db.close()
        sys.exit(0)

    db = WaraDB()
    managers = [TableManager(s, db=db, create=False) for s in targets]
    if cmd == "sync":
        for m in managers:
            m.sync(prune="--prune" in flags, prune_columns="--prune-columns" in flags,
                   keep_poses="--keep-poses" in flags, reset_runtime="--reset-runtime" in flags,
                   dry_run="--dry-run" in flags)
            print()
    elif cmd == "list":
        for m in managers:
            m.ensure_table()
    elif cmd == "rename":
        if len(managers) != 1 or len(rest) != 2:
            sys.exit("Usage: python DB_updates.py assets|vision rename OLD NEW")
        m = managers[0]
        old, new = rest
        if m.spec.primary_key == "object_id":
            old, new = int(old), int(new)
        n = m.rename_row(old, new)
        print(f"Renamed {old} -> {new}" if n else f"No row with {m.spec.primary_key}={old!r}")
        print("Remember to rename it in the rows list of DB_updates.py too.")
    else:
        sys.exit(USAGE)

    if cmd in ("sync", "list", "rename") and "--dry-run" not in flags:
        for m in managers:
            _print_rows(m)
    db.close()