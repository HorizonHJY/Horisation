#!/usr/bin/env python3
"""Read-only SQLite audit tool.

Inspect a SQLite database file without ever writing to it.

Opening strategy:
  1. Try ``file:<abs>?mode=ro`` which is strictly read-only but still
     requires SQLite to be able to update the ``-wal``/``-shm`` sidecar
     files for a WAL-mode database.
  2. If that fails (for example a ``.backup`` snapshot that retains WAL
     journal mode but lives in a directory where SQLite cannot touch the
     sidecars), fall back to ``file:<abs>?mode=ro&immutable=1``. The
     snapshot is a private copy for the reviewer, so promising SQLite
     the bytes will not change is safe.

Stdlib only.
"""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
import sys
from typing import Any


SCHEMA_SKIP_PREFIX = "sqlite_"
BIG_TABLE_THRESHOLD = 100_000

# EXPLAIN opcodes that mutate storage. The write-mode Transaction opcode
# (p2 != 0) is checked separately so that ``DELETE FROM t`` with no WHERE
# (which SQLite optimises into ``Clear``) is still rejected.
_WRITE_OPCODES = frozenset(
    {
        "Insert",
        "InsertInt",
        "IdxInsert",
        "Delete",
        "IdxDelete",
        "Update",
        "VUpdate",
        "OpenWrite",
        "CreateBtree",
        "CreateTable",
        "CreateIndex",
        "Destroy",
        "DropTable",
        "DropIndex",
        "DropTrigger",
        "DropView",
        "Clear",
        "ResetSorter",
        "RenameTable",
        "VRename",
    }
)


def _try_open(uri: str) -> sqlite3.Connection:
    """Open the URI and force an actual file open via a trivial query."""
    conn = sqlite3.connect(uri, uri=True)
    # ``sqlite3.connect`` is lazy on some builds; this forces the open so
    # a WAL/permission problem surfaces here and can be retried.
    conn.execute("SELECT 1").fetchone()
    return conn


def _open_ro(db_path: str) -> sqlite3.Connection:
    """Open the database strictly read-only, with an immutable fallback."""
    abs_path = os.path.abspath(db_path)
    if not os.path.isfile(abs_path):
        raise FileNotFoundError(f"database file not found: {abs_path}")
    primary_uri = f"file:{abs_path}?mode=ro"
    try:
        conn = _try_open(primary_uri)
    except sqlite3.OperationalError as exc_first:
        fallback_uri = f"file:{abs_path}?mode=ro&immutable=1"
        try:
            conn = _try_open(fallback_uri)
        except sqlite3.OperationalError as exc_second:
            raise RuntimeError(
                "cannot open database read-only "
                f"(mode=ro: {exc_first}; immutable fallback: {exc_second})"
            ) from exc_second
    conn.row_factory = sqlite3.Row
    return conn


def _fetch_scalar(conn: sqlite3.Connection, sql: str) -> Any:
    cur = conn.execute(sql)
    row = cur.fetchone()
    return row[0] if row is not None else None


def _file_info(db_path: str) -> dict[str, Any]:
    abs_path = os.path.abspath(db_path)
    info: dict[str, Any] = {
        "path": abs_path,
        "size_bytes": os.path.getsize(abs_path),
    }
    for suffix in ("-wal", "-shm"):
        sidecar = abs_path + suffix
        info[f"{suffix.lstrip('-')}_size_bytes"] = (
            os.path.getsize(sidecar) if os.path.isfile(sidecar) else None
        )
    return info


def _pragmas(conn: sqlite3.Connection) -> dict[str, Any]:
    keys = [
        "page_size",
        "page_count",
        "freelist_count",
        "journal_mode",
        "foreign_keys",
        "busy_timeout",
        "user_version",
    ]
    out: dict[str, Any] = {}
    for key in keys:
        out[key] = _fetch_scalar(conn, f"PRAGMA {key}")
    out["sqlite_version"] = sqlite3.sqlite_version
    return out


def _quick_check(conn: sqlite3.Connection) -> list[str]:
    rows = conn.execute("PRAGMA quick_check").fetchall()
    return [r[0] for r in rows]


def _list_tables(conn: sqlite3.Connection) -> list[str]:
    rows = conn.execute(
        "SELECT name FROM sqlite_master "
        "WHERE type='table' AND name NOT LIKE 'sqlite_%' "
        "ORDER BY name"
    ).fetchall()
    return [r[0] for r in rows]


def _table_row_count(conn: sqlite3.Connection, table: str) -> int:
    # Table names come from sqlite_master; quote with double quotes.
    quoted = '"' + table.replace('"', '""') + '"'
    return int(_fetch_scalar(conn, f"SELECT COUNT(*) FROM {quoted}") or 0)


def _table_columns(conn: sqlite3.Connection, table: str) -> list[dict[str, Any]]:
    quoted = '"' + table.replace('"', '""') + '"'
    rows = conn.execute(f"PRAGMA table_info({quoted})").fetchall()
    return [
        {
            "cid": r["cid"],
            "name": r["name"],
            "type": r["type"],
            "notnull": bool(r["notnull"]),
            "default": r["dflt_value"],
            "pk": int(r["pk"]),
        }
        for r in rows
    ]


def _table_indexes(conn: sqlite3.Connection, table: str) -> list[dict[str, Any]]:
    quoted = '"' + table.replace('"', '""') + '"'
    rows = conn.execute(f"PRAGMA index_list({quoted})").fetchall()
    indexes = []
    for r in rows:
        idx_name = r["name"]
        idx_quoted = '"' + idx_name.replace('"', '""') + '"'
        cols = conn.execute(f"PRAGMA index_info({idx_quoted})").fetchall()
        indexes.append(
            {
                "name": idx_name,
                "unique": bool(r["unique"]),
                "origin": r["origin"],
                "columns": [c["name"] for c in cols],
            }
        )
    return indexes


def _table_foreign_keys(conn: sqlite3.Connection, table: str) -> list[dict[str, Any]]:
    quoted = '"' + table.replace('"', '""') + '"'
    rows = conn.execute(f"PRAGMA foreign_key_list({quoted})").fetchall()
    return [
        {
            "id": r["id"],
            "seq": r["seq"],
            "from": r["from"],
            "to_table": r["table"],
            "to": r["to"],
            "on_update": r["on_update"],
            "on_delete": r["on_delete"],
            "match": r["match"],
        }
        for r in rows
    ]


def _collect_tables(conn: sqlite3.Connection) -> list[dict[str, Any]]:
    tables = []
    for name in _list_tables(conn):
        tables.append(
            {
                "name": name,
                "row_count": _table_row_count(conn, name),
                "columns": _table_columns(conn, name),
                "indexes": _table_indexes(conn, name),
                "foreign_keys": _table_foreign_keys(conn, name),
            }
        )
    return tables


def _index_prefixes(table: dict[str, Any]) -> list[list[str]]:
    """Return the ordered leftmost-column lists for every covering source
    (declared indexes plus the PRIMARY KEY column order)."""
    prefixes: list[list[str]] = []
    for idx in table["indexes"]:
        if idx["columns"]:
            prefixes.append(list(idx["columns"]))
    pk_cols = [c for c in table["columns"] if c["pk"] and c["pk"] > 0]
    if pk_cols:
        pk_cols_sorted = sorted(pk_cols, key=lambda c: c["pk"])
        prefixes.append([c["name"] for c in pk_cols_sorted])
    return prefixes


def _compute_flags(tables: list[dict[str, Any]]) -> dict[str, Any]:
    missing_pk: list[str] = []
    big_tables: list[dict[str, Any]] = []
    empty_tables: list[str] = []
    fk_no_index: list[dict[str, Any]] = []
    duplicate_indexes: list[dict[str, Any]] = []

    for t in tables:
        name = t["name"]
        has_pk = any(c["pk"] for c in t["columns"])
        if not has_pk:
            missing_pk.append(name)
        if t["row_count"] > BIG_TABLE_THRESHOLD:
            big_tables.append({"name": name, "row_count": t["row_count"]})
        if t["row_count"] == 0:
            empty_tables.append(name)

        # Group FK columns by FK id to handle composite foreign keys.
        fks_by_id: dict[int, list[dict[str, Any]]] = {}
        for fk in t["foreign_keys"]:
            fks_by_id.setdefault(int(fk["id"]), []).append(fk)

        prefixes = _index_prefixes(t)
        for fk_id in sorted(fks_by_id):
            parts = sorted(fks_by_id[fk_id], key=lambda f: int(f["seq"]))
            fk_tuple = [p["from"] for p in parts]
            covered = any(
                len(pref) >= len(fk_tuple) and pref[: len(fk_tuple)] == fk_tuple
                for pref in prefixes
            )
            if not covered:
                fk_no_index.append(
                    {
                        "table": name,
                        "columns": fk_tuple,
                        "to_table": parts[0]["to_table"],
                    }
                )

        # Duplicate index definitions within the same table.
        seen: dict[tuple, str] = {}
        for idx in t["indexes"]:
            key = (tuple(idx["columns"]), idx["unique"])
            if key in seen:
                duplicate_indexes.append(
                    {
                        "table": name,
                        "columns": list(idx["columns"]),
                        "indexes": [seen[key], idx["name"]],
                    }
                )
            else:
                seen[key] = idx["name"]

    return {
        "tables_without_primary_key": missing_pk,
        "foreign_keys_without_index": fk_no_index,
        "large_tables_over_100k": big_tables,
        "empty_tables": empty_tables,
        "duplicate_indexes": duplicate_indexes,
    }


def _top_tables(tables: list[dict[str, Any]], n: int) -> list[dict[str, Any]]:
    ranked = sorted(tables, key=lambda t: t["row_count"], reverse=True)
    return [{"name": t["name"], "row_count": t["row_count"]} for t in ranked[:n]]


# --- EXPLAIN mode -----------------------------------------------------------


def _validate_readonly(conn: sqlite3.Connection, sql: str) -> list[sqlite3.Row]:
    """Compile ``sql`` with EXPLAIN on a mode=ro connection and reject any
    statement that is not a single read-only statement.

    Relying on ``conn.execute`` enforces the single-statement rule
    (ProgrammingError on multiple statements) without a fragile regex, so
    semicolons inside string literals are not confused for separators.
    Inspecting the EXPLAIN opcodes closes CTE-prefixed DML
    (``WITH x AS (SELECT 1) DELETE FROM t``) that the mode=ro connection
    would still compile successfully.
    """
    stripped = sql.strip()
    if not stripped:
        raise ValueError("empty SQL")
    try:
        cur = conn.execute("EXPLAIN " + stripped)
        rows = cur.fetchall()
    except sqlite3.ProgrammingError as exc:
        raise ValueError(f"only a single statement is allowed: {exc}") from exc
    except sqlite3.Warning as exc:  # legacy error class on some builds
        raise ValueError(f"only a single statement is allowed: {exc}") from exc
    except sqlite3.OperationalError as exc:
        raise ValueError(f"SQL could not be prepared read-only: {exc}") from exc

    for row in rows:
        opcode = row["opcode"] if "opcode" in row.keys() else row[1]
        if opcode in _WRITE_OPCODES:
            raise ValueError(
                f"only read-only statements are allowed (write opcode: {opcode})"
            )
        if opcode == "Transaction":
            p2 = row["p2"] if "p2" in row.keys() else row[3]
            if int(p2) != 0:
                raise ValueError(
                    "only read-only statements are allowed (write transaction)"
                )
    return rows


def _explain_plan(conn: sqlite3.Connection, sql: str) -> list[dict[str, Any]]:
    _validate_readonly(conn, sql)
    rows = conn.execute("EXPLAIN QUERY PLAN " + sql.strip()).fetchall()
    out = []
    for r in rows:
        keys = r.keys()
        out.append(
            {
                "id": r["id"],
                "parent": r["parent"],
                "notused": r["notused"] if "notused" in keys else None,
                "detail": r["detail"],
            }
        )
    return out


# --- Report building --------------------------------------------------------


def build_report(
    db_path: str,
    top_n: int = 10,
    explain_sql: str | None = None,
) -> dict[str, Any]:
    conn = _open_ro(db_path)
    try:
        file_info = _file_info(db_path)
        pragmas = _pragmas(conn)
        quick_check = _quick_check(conn)
        tables = _collect_tables(conn)
        flags = _compute_flags(tables)
        top = _top_tables(tables, top_n)
        report: dict[str, Any] = {
            "file": file_info,
            "pragmas": pragmas,
            "quick_check": quick_check,
            "tables": tables,
            "flags": flags,
            "top_tables": top,
        }
        if explain_sql is not None:
            report["explain"] = {
                "sql": explain_sql.strip(),
                "plan": _explain_plan(conn, explain_sql),
            }
        return report
    finally:
        conn.close()


def _md_escape(val: Any) -> str:
    if val is None:
        return ""
    s = str(val)
    return s.replace("|", "\\|")


def render_markdown(report: dict[str, Any]) -> str:
    lines: list[str] = []
    f = report["file"]
    p = report["pragmas"]

    lines.append("# SQLite audit report")
    lines.append("")
    lines.append("## Summary")
    lines.append("")
    lines.append(f"- Path: `{f['path']}`")
    lines.append(f"- Size: {f['size_bytes']} bytes")
    if f.get("wal_size_bytes") is not None:
        lines.append(f"- WAL sidecar: {f['wal_size_bytes']} bytes")
    if f.get("shm_size_bytes") is not None:
        lines.append(f"- SHM sidecar: {f['shm_size_bytes']} bytes")
    lines.append(f"- SQLite version: {p['sqlite_version']}")
    lines.append(f"- page_size: {p['page_size']}")
    lines.append(f"- page_count: {p['page_count']}")
    lines.append(f"- freelist_count: {p['freelist_count']}")
    lines.append(f"- journal_mode: {p['journal_mode']}")
    lines.append(f"- foreign_keys: {p['foreign_keys']}")
    lines.append(f"- busy_timeout: {p['busy_timeout']}")
    lines.append(f"- user_version: {p['user_version']}")
    lines.append(f"- quick_check: {', '.join(report['quick_check'])}")
    lines.append("")

    lines.append("## Flags")
    lines.append("")
    flags = report["flags"]
    lines.append(
        "- Tables without a primary key: "
        + (", ".join(flags["tables_without_primary_key"]) or "none")
    )
    if flags["foreign_keys_without_index"]:
        lines.append("- Foreign-key columns without a covering index:")
        for item in flags["foreign_keys_without_index"]:
            cols = ", ".join(item["columns"])
            lines.append(
                f"  - `{item['table']}`({cols}) -> `{item['to_table']}`"
            )
    else:
        lines.append("- Foreign-key columns without a covering index: none")
    if flags["large_tables_over_100k"]:
        lines.append("- Large tables (>100k rows):")
        for item in flags["large_tables_over_100k"]:
            lines.append(f"  - `{item['name']}`: {item['row_count']} rows")
    else:
        lines.append("- Large tables (>100k rows): none")
    lines.append(
        "- Empty tables: " + (", ".join(flags["empty_tables"]) or "none")
    )
    if flags["duplicate_indexes"]:
        lines.append("- Duplicate index definitions:")
        for item in flags["duplicate_indexes"]:
            cols = ", ".join(item["columns"])
            idxs = ", ".join(item["indexes"])
            lines.append(f"  - `{item['table']}` on ({cols}): {idxs}")
    else:
        lines.append("- Duplicate index definitions: none")
    lines.append("")

    lines.append(f"## Top {len(report['top_tables'])} tables by row count")
    lines.append("")
    lines.append("| Table | Rows |")
    lines.append("|---|---:|")
    for t in report["top_tables"]:
        lines.append(f"| `{_md_escape(t['name'])}` | {t['row_count']} |")
    lines.append("")

    lines.append("## Tables")
    lines.append("")
    for t in report["tables"]:
        lines.append(f"### `{t['name']}` ({t['row_count']} rows)")
        lines.append("")
        lines.append("Columns:")
        lines.append("")
        lines.append("| # | Name | Type | NotNull | Default | PK |")
        lines.append("|---:|---|---|:---:|---|:---:|")
        for c in t["columns"]:
            lines.append(
                "| {cid} | `{name}` | {typ} | {nn} | {dflt} | {pk} |".format(
                    cid=c["cid"],
                    name=_md_escape(c["name"]),
                    typ=_md_escape(c["type"]),
                    nn="Y" if c["notnull"] else "",
                    dflt=_md_escape(c["default"]),
                    pk=c["pk"] if c["pk"] else "",
                )
            )
        lines.append("")
        if t["indexes"]:
            lines.append("Indexes:")
            lines.append("")
            lines.append("| Name | Unique | Columns |")
            lines.append("|---|:---:|---|")
            for idx in t["indexes"]:
                lines.append(
                    "| `{n}` | {u} | {c} |".format(
                        n=_md_escape(idx["name"]),
                        u="Y" if idx["unique"] else "",
                        c=", ".join(f"`{_md_escape(x)}`" for x in idx["columns"]),
                    )
                )
            lines.append("")
        else:
            lines.append("Indexes: none")
            lines.append("")
        if t["foreign_keys"]:
            lines.append("Foreign keys:")
            lines.append("")
            lines.append("| From | To table | To column | On delete |")
            lines.append("|---|---|---|---|")
            for fk in t["foreign_keys"]:
                lines.append(
                    "| `{fr}` | `{tt}` | `{tc}` | {od} |".format(
                        fr=_md_escape(fk["from"]),
                        tt=_md_escape(fk["to_table"]),
                        tc=_md_escape(fk["to"]),
                        od=_md_escape(fk["on_delete"]),
                    )
                )
            lines.append("")
        else:
            lines.append("Foreign keys: none")
            lines.append("")

    if "explain" in report:
        lines.append("## EXPLAIN QUERY PLAN")
        lines.append("")
        lines.append("```sql")
        lines.append(report["explain"]["sql"])
        lines.append("```")
        lines.append("")
        lines.append("| id | parent | detail |")
        lines.append("|---:|---:|---|")
        for row in report["explain"]["plan"]:
            lines.append(
                f"| {row['id']} | {row['parent']} | {_md_escape(row['detail'])} |"
            )
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Read-only SQLite audit tool.",
    )
    parser.add_argument("--db", required=True, help="path to SQLite database file")
    parser.add_argument("--json", dest="json_out", help="also write JSON to this path")
    parser.add_argument(
        "--explain",
        dest="explain_sql",
        help="run EXPLAIN QUERY PLAN for a single read-only statement",
    )
    parser.add_argument(
        "--top",
        type=int,
        default=10,
        help="number of largest tables to list (default 10)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    try:
        args = _parse_args(argv)
        if args.top < 0:
            print("--top must be >= 0", file=sys.stderr)
            return 2
        report = build_report(
            db_path=args.db,
            top_n=args.top,
            explain_sql=args.explain_sql,
        )
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except sqlite3.Error as exc:
        print(f"sqlite error: {exc}", file=sys.stderr)
        return 1

    if args.json_out:
        try:
            with open(args.json_out, "w", encoding="utf-8") as fh:
                json.dump(report, fh, indent=2, ensure_ascii=False, default=str)
        except OSError as exc:
            print(f"error writing JSON: {exc}", file=sys.stderr)
            return 1

    sys.stdout.write(render_markdown(report))
    return 0


if __name__ == "__main__":
    sys.exit(main())
