"""
wara_db.py - tiny helper for the WARA Challenge central database (Postgres/TimescaleDB).

Setup (once):
    pip install "psycopg[binary]"

Connection:
    Works out of the box with the team defaults below (DB_HOST, DB_PASSWORD ...).
    If the host IP changed, set WARA_DB_HOST=<new-ip>. To override everything:
    set WARA_DB_URL=postgresql://wara:<password>@<db-host>:5432/wara      (Windows cmd)
    $env:WARA_DB_URL="postgresql://wara:<password>@<db-host>:5432/wara"   (PowerShell)
    export WARA_DB_URL=postgresql://wara:<password>@<db-host>:5432/wara   (Linux/macOS)
  or pass it directly:  db = WaraDB("postgresql://...")

Quick check from a terminal:
    python wara_db.py check                 # is the DB up? version + tables
    python wara_db.py tables                # list tables
    python wara_db.py describe robot_pose   # columns of a table
    python wara_db.py sql "SELECT * FROM stations"

In Python:
    from wara_db import WaraDB
    db = WaraDB()
    db.insert("events", {"ts": db.now(), "run_id": run_id, "subsystem": "vision",
                         "event_type": "test", "details": {"hello": 1}})
    rows = db.select("events", where={"subsystem": "vision"}, order_by="ts DESC", limit=10)

Notes:
  - Python dicts are stored as JSONB automatically. Python lists become Postgres
    arrays (e.g. covariance, joint names). To store a list as JSONB, wrap it: Jsonb([...]).
  - Every row returned is a plain dict.
  - Every call commits immediately (autocommit). Use `with db.transaction():` to group writes.
  - Shared tables are defined in database/schema/*.sql - ask Oscar before changing them.
    Use create_table() for your own scratch/experiment tables (prefix them, e.g. "vis_").
"""

from __future__ import annotations

import os
import sys
from datetime import datetime, timezone
from typing import Any, Iterable

try:
    import psycopg
    from psycopg import sql
    from psycopg.rows import dict_row
    from psycopg.types.json import Jsonb
except ImportError:  # pragma: no cover
    sys.exit('Missing driver. Run:  pip install "psycopg[binary]"')

__all__ = ["WaraDB", "Jsonb"]

# ---- Team connection defaults (used when WARA_DB_URL is not set) ----------
# The host IP changes on eduroam (~every 4 h). Ask Oscar for the current one and
# either edit DB_HOST here or set WARA_DB_HOST in your environment.
DEFAULT_HOST = "192.168.50.227"
DB_PORT = 5432
DB_NAME = "wara"
DB_USER = "wara"
DB_PASSWORD = 'wara_pass'
# DEFAULT_URL = f"postgresql://{DB_USER}:{DB_PASSWORD}@{DB_HOST}:{DB_PORT}/{DB_NAME}"


def _adapt(value: Any) -> Any:
    """dict -> JSONB; everything else passes through (lists become arrays)."""
    return Jsonb(value) if isinstance(value, dict) else value


def _where(where: dict | None) -> tuple[sql.Composable, list]:
    """{'col': val, 'col2': None} -> WHERE col = %s AND col2 IS NULL"""
    if not where:
        return sql.SQL(""), []
    parts, params = [], []
    for col, val in where.items():
        if val is None:
            parts.append(sql.SQL("{} IS NULL").format(sql.Identifier(col)))
        else:
            parts.append(sql.SQL("{} = %s").format(sql.Identifier(col)))
            params.append(_adapt(val))
    return sql.SQL(" WHERE ") + sql.SQL(" AND ").join(parts), params


class WaraDB:
    def __init__(self, url: str | None = None, host: str | None = None, connect_timeout: int = 5):
        if url:
            self.url = url
        else:
            db_host = host or os.environ.get("WARA_DB_HOST") or DEFAULT_HOST # Priority: passed host -> env variable -> hardcoded default
            self.url = f"postgresql://{DB_USER}:{DB_PASSWORD}@{db_host}:{DB_PORT}/{DB_NAME}"
            
        self.conn = psycopg.connect(
            self.url, autocommit=True, row_factory=dict_row, connect_timeout=connect_timeout
        )

    # ------------------------------------------------------------------ basics
    def close(self) -> None:
        self.conn.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def transaction(self):
        """with db.transaction(): ...  -> all writes inside commit together or not at all."""
        return self.conn.transaction()

    @staticmethod
    def now() -> datetime:
        return datetime.now(timezone.utc)

    def query(self, query: str | sql.Composable, params: Iterable | dict | None = None) -> list[dict]:
        """Run any SQL that returns rows. Use %s placeholders, never f-strings."""
        with self.conn.cursor() as cur:
            cur.execute(query, params)
            return cur.fetchall() if cur.description else []

    def execute(self, query: str | sql.Composable, params: Iterable | dict | None = None) -> int:
        """Run SQL that doesn't return rows (INSERT/UPDATE/DDL). Returns affected row count."""
        with self.conn.cursor() as cur:
            cur.execute(query, params)
            return cur.rowcount

    # ------------------------------------------------------------- inspection
    def check(self) -> dict:
        """Ping the server and report version, TimescaleDB, and table count."""
        info = self.query(
            "SELECT version() AS postgres, current_database() AS database, "
            "current_user AS user, inet_server_addr()::text AS server_ip"
        )[0]
        ts = self.query("SELECT extversion FROM pg_extension WHERE extname = 'timescaledb'")
        info["timescaledb"] = ts[0]["extversion"] if ts else None
        info["tables"] = len(self.tables())
        return info

    def tables(self) -> list[str]:
        rows = self.query(
            "SELECT table_name FROM information_schema.tables "
            "WHERE table_schema = 'public' AND table_type = 'BASE TABLE' ORDER BY table_name"
        )
        return [r["table_name"] for r in rows]

    def describe(self, table: str) -> list[dict]:
        return self.query(
            "SELECT column_name, data_type, is_nullable, column_default "
            "FROM information_schema.columns WHERE table_schema = 'public' AND table_name = %s "
            "ORDER BY ordinal_position",
            (table,),
        )

    # ------------------------------------------------------------------- CRUD
    def insert(self, table: str, rows: dict | list[dict], returning: str | None = "*") -> list[dict]:
        """Insert one row (dict) or many (list of dicts). Omitted columns get their DB default."""
        rows = [rows] if isinstance(rows, dict) else list(rows)
        if not rows:
            return []
        cols = list(rows[0].keys())
        if any(set(r) != set(cols) for r in rows):  # mixed keys -> insert row by row
            out: list[dict] = []
            for r in rows:
                out.extend(self.insert(table, r, returning))
            return out
        q = sql.SQL("INSERT INTO {} ({}) VALUES ({})").format(
            sql.Identifier(table),
            sql.SQL(", ").join(map(sql.Identifier, cols)),
            sql.SQL(", ").join(sql.Placeholder() * len(cols)),
        )
        if returning:
            q += sql.SQL(" RETURNING ") + (
                sql.SQL("*") if returning == "*" else sql.Identifier(returning)
            )
        values = [[_adapt(r[c]) for c in cols] for r in rows]
        out: list[dict] = []
        with self.conn.cursor() as cur:
            if len(values) == 1:
                cur.execute(q, values[0])
                if returning:
                    out = cur.fetchall()
            else:
                cur.executemany(q, values, returning=bool(returning))
                if returning:
                    while True:
                        out.extend(cur.fetchall())
                        if not cur.nextset():
                            break
        return out

    def select(
        self,
        table: str,
        where: dict | None = None,
        columns: list[str] | None = None,
        order_by: str | None = None,
        limit: int | None = None,
    ) -> list[dict]:
        """Simple equality filters. For anything fancier, use query()."""
        cols = sql.SQL(", ").join(map(sql.Identifier, columns)) if columns else sql.SQL("*")
        w, params = _where(where)
        q = sql.SQL("SELECT {} FROM {}").format(cols, sql.Identifier(table)) + w
        if order_by:  # e.g. "ts DESC"
            name, _, direction = order_by.partition(" ")
            direction = direction.strip().upper()
            if direction not in ("", "ASC", "DESC"):
                raise ValueError("order_by must be 'column' or 'column ASC|DESC'")
            q += sql.SQL(" ORDER BY {} {}").format(sql.Identifier(name), sql.SQL(direction))
        if limit:
            q += sql.SQL(" LIMIT %s")
            params.append(int(limit))
        return self.query(q, params)

    def update(self, table: str, values: dict, where: dict) -> int:
        """Update rows matching `where` (required - no accidental full-table updates)."""
        if not where:
            raise ValueError("update() needs a where={...} filter")
        sets = sql.SQL(", ").join(
            sql.SQL("{} = %s").format(sql.Identifier(c)) for c in values
        )
        w, wparams = _where(where)
        q = sql.SQL("UPDATE {} SET ").format(sql.Identifier(table)) + sets + w
        return self.execute(q, [_adapt(v) for v in values.values()] + wparams)

    def delete(self, table: str, where: dict) -> int:
        """Delete rows matching `where` (required)."""
        if not where:
            raise ValueError("delete() needs a where={...} filter")
        w, params = _where(where)
        return self.execute(sql.SQL("DELETE FROM {}").format(sql.Identifier(table)) + w, params)

    def create_table(
        self,
        table: str,
        columns: dict[str, str],
        primary_key: str | list[str] | None = None,
        hypertable_on: str | None = None,
    ) -> None:
        """
        Create a table if it doesn't exist.
            db.create_table("vis_test", {"ts": "timestamptz NOT NULL", "score": "real",
                                         "extras": "jsonb DEFAULT '{}'"}, hypertable_on="ts")
        Column types are raw SQL (text, int, real, double precision, timestamptz, jsonb, uuid, ...).
        hypertable_on: turn it into a TimescaleDB time-series table on that time column.
        """
        defs = [sql.SQL("{} {}").format(sql.Identifier(c), sql.SQL(t)) for c, t in columns.items()]
        if primary_key:
            pk = [primary_key] if isinstance(primary_key, str) else primary_key
            defs.append(sql.SQL("PRIMARY KEY ({})").format(sql.SQL(", ").join(map(sql.Identifier, pk))))
        with self.transaction():
            self.execute(
                sql.SQL("CREATE TABLE IF NOT EXISTS {} ({})").format(
                    sql.Identifier(table), sql.SQL(", ").join(defs)
                )
            )
            if hypertable_on:
                self.execute(
                    "SELECT create_hypertable(%s, %s, if_not_exists => TRUE)", (table, hypertable_on)
                )

    def drop_table(self, table: str, confirm: bool = False) -> None:
        if not confirm:
            raise ValueError("drop_table() deletes all data - call with confirm=True")
        self.execute(sql.SQL("DROP TABLE IF EXISTS {}").format(sql.Identifier(table)))

    # ------------------------------------------------- WARA schema shortcuts
    def start_run(self, source: str, subtask: str, name: str | None = None, **extra) -> str:
        """source: real|agx_sim|isaac_sim|mock ; subtask: navigation|pick_and_place|integrated"""
        row = self.insert("runs", {"source": source, "subtask": subtask, "name": name,
                                   "status": "running", "started_at": self.now(), **extra})[0]
        return row["run_id"]

    def end_run(self, run_id, status: str = "completed") -> None:
        self.update("runs", {"status": status, "ended_at": self.now()}, {"run_id": run_id})

    def log_event(self, run_id, subsystem: str, event_type: str, message: str | None = None,
                  severity: str = "info", details: dict | None = None) -> None:
        self.insert("events", {"ts": self.now(), "run_id": run_id, "subsystem": subsystem,
                               "severity": severity, "event_type": event_type,
                               "message": message, "details": details or {}}, returning=None)

    def write_pose(self, run_id, robot_id: str, frame_id: str, xyz, quat_xyzw,
                   source: str = "real", covariance: list | None = None, ts=None) -> None:
        x, y, z = xyz
        qx, qy, qz, qw = quat_xyzw
        self.insert("robot_pose", {"ts": ts or self.now(), "run_id": run_id, "robot_id": robot_id,
                                   "frame_id": frame_id, "source": source,
                                   "x": x, "y": y, "z": z, "qx": qx, "qy": qy, "qz": qz, "qw": qw,
                                   "covariance": covariance}, returning=None)

    def upsert_state(self, key: str, value: dict, run_id=None, frame_id: str | None = None) -> None:
        """Live snapshot, e.g. key='gpss.pose'. Overwrites the previous value for that key."""
        self.execute(
            "INSERT INTO latest_state (key, run_id, ts, frame_id, value) VALUES (%s, %s, now(), %s, %s) "
            "ON CONFLICT (key) DO UPDATE SET run_id = EXCLUDED.run_id, ts = EXCLUDED.ts, "
            "frame_id = EXCLUDED.frame_id, value = EXCLUDED.value, updated_at = now()",
            (key, run_id, frame_id, Jsonb(value)),
        )

    def get_state(self, key: str) -> dict | None:
        rows = self.select("latest_state", where={"key": key})
        return rows[0] if rows else None

    def log_decision(self, run_id, agent: str, decision: dict, input: dict | None = None,
                     model: str | None = None, latency_ms: float | None = None) -> None:
        self.insert("decision_log", {"run_id": run_id, "agent": agent, "model": model,
                                     "input": input or {}, "decision": decision,
                                     "latency_ms": latency_ms}, returning=None)

    # --- task blackboard (contracts v0.1) ---
    def claim_task(self, assignee: str, claimer: str) -> dict | None:
        """Grab the next 'ready' task for your subsystem. None = nothing to do."""
        rows = self.query("SELECT * FROM claim_task(%s, %s)", (assignee, claimer))
        return rows[0] if rows else None

    def heartbeat(self, task_id) -> None:
        """Call every ~2 s while working on a claimed task."""
        self.execute("UPDATE tasks SET last_heartbeat = now() WHERE task_id = %s", (task_id,))

    def finish_task(self, task_id, success: bool, result: dict | None = None) -> None:
        self.update("tasks", {"status": "succeeded" if success else "failed",
                              "result": result or {}}, {"task_id": task_id})

    def listen_tasks(self, timeout: float | None = None):
        """Yield task change notifications (dicts) as they happen. Blocks; use a separate WaraDB."""
        import json
        self.execute("LISTEN task_events")
        for n in self.conn.notifies(timeout=timeout):
            yield json.loads(n.payload)


# ---------------------------------------------------------------------- CLI
def _print_rows(rows: list[dict]) -> None:
    if not rows:
        print("(no rows)")
        return
    cols = list(rows[0].keys())
    widths = {c: min(40, max(len(c), *(len(str(r[c])) for r in rows))) for c in cols}
    print("  ".join(c.ljust(widths[c]) for c in cols))
    print("  ".join("-" * widths[c] for c in cols))
    for r in rows:
        print("  ".join(str(r[c])[: widths[c]].ljust(widths[c]) for c in cols))


def main(argv: list[str]) -> int:
    if not argv or argv[0] in ("-h", "--help"):
        print(__doc__)
        return 0
    cmd, args = argv[0], argv[1:]
    try:
        db = WaraDB()
    except Exception as e:
        print(f"Could not connect: {e}")
        return 1
    with db:
        if cmd == "check":
            for k, v in db.check().items():
                print(f"{k:12} {v}")
            print("OK - database is reachable")
        elif cmd == "tables":
            print("\n".join(db.tables()))
        elif cmd == "describe" and args:
            _print_rows(db.describe(args[0]))
        elif cmd == "sql" and args:
            _print_rows(db.query(args[0]))
        else:
            print(f"Unknown command: {' '.join(argv)}  (try --help)")
            return 2
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
