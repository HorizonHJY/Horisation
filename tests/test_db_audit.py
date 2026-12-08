"""Tests for scripts/db_audit.py."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPT = REPO_ROOT / "scripts" / "db_audit.py"


def _load_db_audit():
    spec = importlib.util.spec_from_file_location("db_audit", SCRIPT)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


db_audit = _load_db_audit()


def _file_hash(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


@pytest.fixture()
def sample_db(tmp_path: Path) -> Path:
    db_path = tmp_path / "sample.db"
    conn = sqlite3.connect(db_path)
    try:
        conn.executescript(
            """
            CREATE TABLE authors (
                id INTEGER PRIMARY KEY,
                name TEXT NOT NULL
            );
            CREATE TABLE books (
                id INTEGER PRIMARY KEY,
                title TEXT NOT NULL,
                author_id INTEGER NOT NULL REFERENCES authors(id) ON DELETE CASCADE
            );
            CREATE INDEX idx_books_author_id ON books(author_id);
            INSERT INTO authors(id, name) VALUES (1, 'Alice'), (2, 'Bob');
            INSERT INTO books(id, title, author_id) VALUES
                (1, 'First', 1), (2, 'Second', 1), (3, 'Third', 2);
            """
        )
        conn.commit()
    finally:
        conn.close()
    return db_path


def _run(args: list[str], cwd: Path | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(SCRIPT), *args],
        cwd=str(cwd or REPO_ROOT),
        capture_output=True,
        text=True,
    )


# --- CLI / report ---------------------------------------------------------


def test_markdown_contains_schema(sample_db: Path) -> None:
    result = _run(["--db", str(sample_db)])
    assert result.returncode == 0, result.stderr
    out = result.stdout
    assert "authors" in out
    assert "books" in out
    assert "idx_books_author_id" in out
    assert "author_id" in out
    assert "CASCADE" in out
    assert "Flags" in out
    assert "Top" in out


def test_audit_does_not_mutate_file(sample_db: Path) -> None:
    before = _file_hash(sample_db)
    before_mtime = os.path.getmtime(sample_db)
    result = _run(["--db", str(sample_db)])
    assert result.returncode == 0, result.stderr
    after = _file_hash(sample_db)
    assert before == after
    assert os.path.getmtime(sample_db) == before_mtime


def test_json_output_has_tables(sample_db: Path, tmp_path: Path) -> None:
    json_path = tmp_path / "report.json"
    result = _run(["--db", str(sample_db), "--json", str(json_path)])
    assert result.returncode == 0, result.stderr
    data = json.loads(json_path.read_text(encoding="utf-8"))
    names = {t["name"] for t in data["tables"]}
    assert {"authors", "books"} <= names
    assert any(t["name"] == "books" for t in data["top_tables"])


def test_missing_db_fails(tmp_path: Path) -> None:
    missing = tmp_path / "nope.db"
    result = _run(["--db", str(missing)])
    assert result.returncode != 0
    assert "not found" in result.stderr or "cannot open" in result.stderr


def test_corrupt_file_fails(tmp_path: Path) -> None:
    bogus = tmp_path / "bogus.db"
    bogus.write_bytes(b"this is not a sqlite database file at all\x00\x01\x02")
    result = _run(["--db", str(bogus)])
    assert result.returncode != 0


# --- EXPLAIN gate ---------------------------------------------------------


def test_explain_accepts_select(sample_db: Path) -> None:
    result = _run(
        ["--db", str(sample_db), "--explain", "SELECT * FROM books WHERE author_id = 1"]
    )
    assert result.returncode == 0, result.stderr
    assert "EXPLAIN QUERY PLAN" in result.stdout


def test_explain_accepts_select_with_semicolon_in_literal(sample_db: Path) -> None:
    # A semicolon inside a string literal must not be treated as a
    # statement terminator.
    result = _run(
        [
            "--db",
            str(sample_db),
            "--explain",
            "SELECT ';' AS semi, title FROM books",
        ]
    )
    assert result.returncode == 0, result.stderr


def test_explain_rejects_update(sample_db: Path) -> None:
    result = _run(
        ["--db", str(sample_db), "--explain", "UPDATE authors SET name='x' WHERE id=1"]
    )
    assert result.returncode != 0


def test_explain_rejects_drop(sample_db: Path) -> None:
    result = _run(["--db", str(sample_db), "--explain", "DROP TABLE authors"])
    assert result.returncode != 0


def test_explain_rejects_chained_statements(sample_db: Path) -> None:
    result = _run(
        [
            "--db",
            str(sample_db),
            "--explain",
            "SELECT 1; SELECT 2",
        ]
    )
    assert result.returncode != 0


@pytest.mark.parametrize(
    "sql",
    [
        # CTE-prefixed DELETE
        "WITH x AS (SELECT id FROM books) DELETE FROM books WHERE id IN (SELECT id FROM x)",
        # CTE-prefixed INSERT
        "WITH x(v) AS (SELECT 'y') INSERT INTO authors(id, name) SELECT 99, v FROM x",
        # CTE-prefixed UPDATE
        "WITH x AS (SELECT 1 AS v) UPDATE authors SET name='x' WHERE id = (SELECT v FROM x)",
    ],
)
def test_explain_rejects_cte_dml(sample_db: Path, sql: str) -> None:
    result = _run(["--db", str(sample_db), "--explain", sql])
    assert result.returncode != 0, result.stdout
    assert "read-only" in result.stderr or "statement" in result.stderr


# --- Open strategy --------------------------------------------------------


def test_wal_mode_database_opens(tmp_path: Path) -> None:
    db_path = tmp_path / "wal.db"
    conn = sqlite3.connect(db_path)
    try:
        conn.execute("PRAGMA journal_mode = WAL")
        conn.executescript(
            """
            CREATE TABLE t (id INTEGER PRIMARY KEY, name TEXT);
            INSERT INTO t(name) VALUES ('a'), ('b');
            """
        )
        conn.commit()
    finally:
        conn.close()
    result = _run(["--db", str(db_path)])
    assert result.returncode == 0, result.stderr
    assert "`t`" in result.stdout


def test_immutable_fallback_is_used_when_primary_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "wal.db"
    conn = sqlite3.connect(db_path)
    try:
        conn.execute("PRAGMA journal_mode = WAL")
        conn.execute("CREATE TABLE t (id INTEGER PRIMARY KEY)")
        conn.commit()
    finally:
        conn.close()

    original_connect = sqlite3.connect
    attempts: list[str] = []

    def fake_connect(*args, **kwargs):
        target = args[0] if args else kwargs.get("database")
        attempts.append(target)
        if "immutable=1" not in target:
            raise sqlite3.OperationalError("unable to open database file")
        return original_connect(*args, **kwargs)

    monkeypatch.setattr(db_audit.sqlite3, "connect", fake_connect)
    conn = db_audit._open_ro(str(db_path))
    try:
        assert any("immutable=1" in u for u in attempts)
        assert any("immutable=1" not in u for u in attempts)
    finally:
        conn.close()


# --- Flags ----------------------------------------------------------------


def test_flags_detect_missing_pk_and_fk_without_index(tmp_path: Path) -> None:
    db_path = tmp_path / "flags.db"
    conn = sqlite3.connect(db_path)
    try:
        conn.executescript(
            """
            CREATE TABLE parent (id INTEGER PRIMARY KEY, label TEXT);
            CREATE TABLE no_pk (name TEXT);
            CREATE TABLE child (
                id INTEGER PRIMARY KEY,
                parent_id INTEGER REFERENCES parent(id)
            );
            INSERT INTO parent(id, label) VALUES (1, 'p');
            """
        )
        conn.commit()
    finally:
        conn.close()

    json_path = tmp_path / "flags.json"
    result = _run(["--db", str(db_path), "--json", str(json_path)])
    assert result.returncode == 0, result.stderr
    data = json.loads(json_path.read_text(encoding="utf-8"))
    flags = data["flags"]
    assert "no_pk" in flags["tables_without_primary_key"]
    # FK flag now reports a column list under "columns".
    fk_cols = {
        (f["table"], tuple(f["columns"])) for f in flags["foreign_keys_without_index"]
    }
    assert ("child", ("parent_id",)) in fk_cols
    assert "no_pk" in flags["empty_tables"]


def test_composite_fk_requires_full_prefix_match(tmp_path: Path) -> None:
    """A composite FK must be considered covered only when an index's
    leftmost columns match the full FK tuple in declaration order."""
    db_path = tmp_path / "composite.db"
    conn = sqlite3.connect(db_path)
    try:
        conn.executescript(
            """
            CREATE TABLE parent (
                a INTEGER NOT NULL,
                b INTEGER NOT NULL,
                PRIMARY KEY (a, b)
            );
            -- Composite FK with no covering index (only a single-column
            -- index on 'a' exists, which does not cover (a, b)).
            CREATE TABLE child_bad (
                id INTEGER PRIMARY KEY,
                a INTEGER NOT NULL,
                b INTEGER NOT NULL,
                FOREIGN KEY (a, b) REFERENCES parent(a, b)
            );
            CREATE INDEX idx_child_bad_a ON child_bad(a);
            -- Composite FK with a covering composite index.
            CREATE TABLE child_good (
                id INTEGER PRIMARY KEY,
                a INTEGER NOT NULL,
                b INTEGER NOT NULL,
                FOREIGN KEY (a, b) REFERENCES parent(a, b)
            );
            CREATE INDEX idx_child_good_ab ON child_good(a, b);
            """
        )
        conn.commit()
    finally:
        conn.close()

    json_path = tmp_path / "composite.json"
    result = _run(["--db", str(db_path), "--json", str(json_path)])
    assert result.returncode == 0, result.stderr
    flags = json.loads(json_path.read_text(encoding="utf-8"))["flags"]
    tables_flagged = {
        (f["table"], tuple(f["columns"])) for f in flags["foreign_keys_without_index"]
    }
    assert ("child_bad", ("a", "b")) in tables_flagged
    # The properly covered composite FK must NOT be flagged.
    assert ("child_good", ("a", "b")) not in tables_flagged
