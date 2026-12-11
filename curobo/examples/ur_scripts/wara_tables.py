"""
wara_tables.py - generic access to ANY table in the WARA database, plus a pose reader for vision output.

Sits on top of wara_db.WaraDB (same connection, same defaults). Table and column names are validated
against the real database schema, so you can pass names around freely without SQL-injection risk.

    from wara_tables import Tables, PoseSource
    t = Tables()

    # ---- read ----
    t.select("manip_parts", where={"role": "part", "enabled": True}, order_by="name")
    t.select("detections", where={"ts": (">", some_datetime)}, order_by="ts DESC", limit=20)
    t.select("stations", where={"name": ["A", "B"]})               # list -> IN
    t.get("manip_parts", {"name": "part_e"})                        # one row or None
    t.latest("detections", key="object_name", ts_col="ts")          # newest row per object
    t.count("events", {"subsystem": "vision"});  t.exists(...)

    # ---- write ----
    t.insert("events", {...});  t.insert("events", [{...}, {...}])
    t.update("manip_parts", {"enabled": False}, where={"name": "part_a"})
    t.upsert("manip_parts", {"name": "part_a", "x": 0.5, ...}, conflict=["name"])
    t.delete("manip_parts", where={"name": "part_a"})

    # ---- explore ----
    t.tables();  t.columns("detections");  t.describe("detections")
    t.query("SELECT ... WHERE x > %s", [0.3])                       # raw SQL escape hatch

where= formats:  {"col": value} equality | {"col": None} IS NULL | {"col": [a, b]} IN
                 {"col": (">", 5)}  with  = != < > <= >= LIKE ILIKE
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any, Optional, Sequence

from psycopg import sql

from wara_db import WaraDB, Jsonb

_OPS = {"=", "!=", "<>", "<", ">", "<=", ">=", "LIKE", "ILIKE"}


def _adapt(v: Any) -> Any:
    return Jsonb(v) if isinstance(v, dict) else v


class Tables:
    def __init__(self, db: Optional[WaraDB] = None, db_host: Optional[str] = None):
        self.db = db or WaraDB(host=db_host)
        self._cols: dict[str, list[str]] = {}

    # ------------------------------------------------------------ schema
    def tables(self) -> list[str]:
        return self.db.tables()

    def describe(self, table: str) -> list[dict]:
        return self.db.describe(table)

    def columns(self, table: str, refresh: bool = False) -> list[str]:
        if refresh or table not in self._cols:
            cols = [r["column_name"] for r in self.db.describe(table)]
            if not cols:
                raise ValueError(f"Table '{table}' does not exist. Available: {self.tables()}")
            self._cols[table] = cols
        return self._cols[table]

    def _check(self, table: str, names: Sequence[str]) -> None:
        valid = self.columns(table)
        bad = [n for n in names if n not in valid]
        if bad:
            raise ValueError(f"Unknown column(s) {bad} in '{table}'. Columns: {valid}")

    # ------------------------------------------------------------ builders
    def _where(self, table: str, where: Optional[dict]):
        if not where:
            return sql.SQL(""), []
        self._check(table, list(where))
        parts, params = [], []
        for col, val in where.items():
            ident = sql.Identifier(col)
            if val is None:
                parts.append(sql.SQL("{} IS NULL").format(ident))
            elif isinstance(val, tuple) and len(val) == 2:
                op, v = val
                op = str(op).upper()
                if op not in _OPS:
                    raise ValueError(f"Operator '{op}' not allowed. Use one of {sorted(_OPS)}")
                parts.append(sql.SQL("{} {} %s").format(ident, sql.SQL(op)))
                params.append(_adapt(v))
            elif isinstance(val, (list, set)):
                parts.append(sql.SQL("{} = ANY(%s)").format(ident))
                params.append(list(val))
            else:
                parts.append(sql.SQL("{} = %s").format(ident))
                params.append(_adapt(val))
        return sql.SQL(" WHERE ") + sql.SQL(" AND ").join(parts), params

    def _order(self, table: str, order_by: Optional[str]):
        if not order_by:
            return sql.SQL("")
        items = []
        for chunk in order_by.split(","):
            name, _, direction = chunk.strip().partition(" ")
            direction = direction.strip().upper()
            if direction not in ("", "ASC", "DESC"):
                raise ValueError("order_by items must be 'col' or 'col ASC|DESC'")
            self._check(table, [name])
            items.append(sql.SQL("{} {}").format(sql.Identifier(name), sql.SQL(direction)))
        return sql.SQL(" ORDER BY ") + sql.SQL(", ").join(items)

    # ------------------------------------------------------------ read
    def select(self, table: str, where: Optional[dict] = None, columns: Optional[list[str]] = None,
               order_by: Optional[str] = None, limit: Optional[int] = None) -> list[dict]:
        if columns:
            self._check(table, columns)
        cols = sql.SQL(", ").join(map(sql.Identifier, columns)) if columns else sql.SQL("*")
        w, params = self._where(table, where)
        q = sql.SQL("SELECT {} FROM {}").format(cols, sql.Identifier(table)) + w + self._order(table, order_by)
        if limit:
            q += sql.SQL(" LIMIT %s")
            params.append(int(limit))
        return self.db.query(q, params)

    def get(self, table: str, where: dict, order_by: Optional[str] = None) -> Optional[dict]:
        rows = self.select(table, where, order_by=order_by, limit=1)
        return rows[0] if rows else None

    def latest(self, table: str, key: str, ts_col: str = "ts", where: Optional[dict] = None) -> list[dict]:
        """Newest row for each distinct value of `key` (e.g. latest detection per object)."""
        self._check(table, [key, ts_col])
        w, params = self._where(table, where)
        q = (sql.SQL("SELECT DISTINCT ON ({k}) * FROM {t}").format(k=sql.Identifier(key), t=sql.Identifier(table))
             + w + sql.SQL(" ORDER BY {k}, {ts} DESC").format(k=sql.Identifier(key), ts=sql.Identifier(ts_col)))
        return self.db.query(q, params)

    def count(self, table: str, where: Optional[dict] = None) -> int:
        w, params = self._where(table, where)
        return self.db.query(sql.SQL("SELECT count(*) AS n FROM {}").format(sql.Identifier(table)) + w, params)[0]["n"]

    def exists(self, table: str, where: dict) -> bool:
        return self.count(table, where) > 0

    def query(self, query, params=None) -> list[dict]:
        return self.db.query(query, params)

    # ------------------------------------------------------------ write
    def insert(self, table: str, rows: dict | list[dict], returning: Optional[str] = "*") -> list[dict]:
        for r in ([rows] if isinstance(rows, dict) else rows):
            self._check(table, list(r))
        return self.db.insert(table, rows, returning=returning)

    def update(self, table: str, values: dict, where: dict) -> int:
        if not where:
            raise ValueError("update() needs a where filter")
        self._check(table, list(values))
        w, wparams = self._where(table, where)
        sets = sql.SQL(", ").join(sql.SQL("{} = %s").format(sql.Identifier(c)) for c in values)
        q = sql.SQL("UPDATE {} SET ").format(sql.Identifier(table)) + sets + w
        return self.db.execute(q, [_adapt(v) for v in values.values()] + wparams)

    def upsert(self, table: str, row: dict, conflict: Sequence[str]) -> None:
        """INSERT, or UPDATE the non-key columns if a row with the same `conflict` columns exists."""
        cols = list(row)
        self._check(table, cols + list(conflict))
        updates = [c for c in cols if c not in conflict]
        q = sql.SQL("INSERT INTO {t} ({c}) VALUES ({v}) ON CONFLICT ({k}) ").format(
            t=sql.Identifier(table),
            c=sql.SQL(", ").join(map(sql.Identifier, cols)),
            v=sql.SQL(", ").join(sql.Placeholder() * len(cols)),
            k=sql.SQL(", ").join(map(sql.Identifier, conflict)),
        )
        if updates:
            q += sql.SQL("DO UPDATE SET ") + sql.SQL(", ").join(
                sql.SQL("{c} = EXCLUDED.{c}").format(c=sql.Identifier(c)) for c in updates)
        else:
            q += sql.SQL("DO NOTHING")
        self.db.execute(q, [_adapt(row[c]) for c in cols])

    def rename_table(self, old: str, new: str) -> None:
        """Rename a whole table (contents untouched). Also renames its primary-key index if it
        follows the default '<table>_pkey' naming."""
        if old not in self.tables():
            raise ValueError(f"Table '{old}' does not exist. Available: {self.tables()}")
        if new in self.tables():
            raise ValueError(f"Table '{new}' already exists")
        with self.db.transaction():
            self.db.execute(sql.SQL("ALTER TABLE {} RENAME TO {}").format(
                sql.Identifier(old), sql.Identifier(new)))
            self.db.execute(sql.SQL("ALTER INDEX IF EXISTS {} RENAME TO {}").format(
                sql.Identifier(f"{old}_pkey"), sql.Identifier(f"{new}_pkey")))
        self._cols.pop(old, None)

    def delete(self, table: str, where: dict) -> int:
        if not where:
            raise ValueError("delete() needs a where filter")
        w, params = self._where(table, where)
        return self.db.execute(sql.SQL("DELETE FROM {}").format(sql.Identifier(table)) + w, params)


class PoseSource:
    """
    Reads object poses (e.g. vision detections) from ANY table, via a column mapping.
    Returns the newest pose per object:  {"part_e": {"pos": [x,y,z], "quat": [qw,qx,qy,qz], "row": {...}}, ...}

        src = PoseSource(t, table="detections", name_col="object_name", ts_col="ts",
                         mapping={"x": "x", "y": "y", "z": "z",
                                  "qx": "qx", "qy": "qy", "qz": "qz", "qw": "qw"},
                         quat_order="xyzw", max_age_s=5)
        poses = src.latest_poses()

    mapping: pose component -> column name in the table (defaults assume columns x,y,z,qw,qx,qy,qz).
    quat_order is only used to document nothing - the output is ALWAYS wxyz; quaternion values are taken
    by component name (qw/qx/qy/qz), so the stored order doesn't matter.
    extra_where: e.g. {"run_id": run_id} or {"confidence": (">", 0.6)}.
    """

    def __init__(self, tables: Tables, table: str = "detections", name_col: str = "name",
                 ts_col: str = "ts", mapping: Optional[dict] = None,
                 max_age_s: Optional[float] = None, extra_where: Optional[dict] = None):
        self.t = tables
        self.table, self.name_col, self.ts_col = table, name_col, ts_col
        self.map = {k: k for k in ("x", "y", "z", "qw", "qx", "qy", "qz")}
        self.map.update(mapping or {})
        self.max_age_s = max_age_s
        self.extra_where = dict(extra_where or {})

    def latest_poses(self) -> dict[str, dict]:
        where = dict(self.extra_where)
        if self.max_age_s:
            where[self.ts_col] = (">", datetime.now(timezone.utc) - timedelta(seconds=self.max_age_s))
        out = {}
        for row in self.t.latest(self.table, key=self.name_col, ts_col=self.ts_col, where=where):
            m = self.map
            out[row[self.name_col]] = {
                "pos": [row[m["x"]], row[m["y"]], row[m["z"]]],
                "quat": [row[m["qw"]], row[m["qx"]], row[m["qy"]], row[m["qz"]]],
                "row": row,
            }
        return out