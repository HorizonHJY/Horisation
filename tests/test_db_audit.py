"""Tests for scripts/db_audit.py."""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPT = REPO_ROOT / "scripts" / "db_audit.py"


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


def test_markdown_contains_schema(sample_db: Path) -> None:
    result = _run(["--db", str(sample_db)])
    assert result.returncode == 0, result.stderr
    out = result.stdout
    assert "authors" in out
    assert "books" in out
    assert "idx_books_author_id" in out
    assert "author_id" in out
    # Foreign key is listed somewhere in the books section.
    assert "CASCADE" in out
    # Flags section renders.
    assert "Flags" in out
    assert "Top" in out


def test_audit_does_not_mutate_file(sample_db: Path) -> None:
    before = _file_hash(sample_db)
    before_mtime = os.path.getmtime(sample_db)
    result = _run(["--db", str(sample_db)])
    assert result.returncode == 0, result.stderr
    after = _file_hash(sample_db)
    assert before == after
    # mtime is stable too.
    assert os.path.getmtime(sample_db) == before_mtime


def test_explain_accepts_select(sample_db: Path) -> None:
    result = _run(
        ["--db", str(sample_db), "--explain", "SELECT * FROM books WHERE author_id = 1"]
    )
    assert result.returncode == 0, result.stderr
    assert "EXPLAIN QUERY PLAN" in result.stdout


def test_explain_rejects_update(sample_db: Path) -> None:
    result = _run(
        ["--db", str(sample_db), "--explain", "UPDATE authors SET name='x' WHERE id=1"]
    )
    assert result.returncode != 0
    assert "SELECT" in result.stderr or "allowed" in result.stderr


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


def test_json_output_has_tables(sample_db: Path, tmp_path: Path) -> None:
    json_path = tmp_path / "report.json"
    result = _run(["--db", str(sample_db), "--json", str(json_path)])
    assert result.returncode == 0, result.stderr
    data = json.loads(json_path.read_text(encoding="utf-8"))
    names = {t["name"] for t in data["tables"]}
    assert {"authors", "books"} <= names
    # Top tables listed by row count.
    assert any(t["name"] == "books" for t in data["top_tables"])


def test_missing_db_fails(tmp_path: Path) -> None:
    missing = tmp_path / "nope.db"
    result = _run(["--db", str(missing)])
    assert result.returncode != 0
    assert "not found" in result.stderr or "cannot open" in result.stderr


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
    fk_cols = {(f["table"], f["column"]) for f in flags["foreign_keys_without_index"]}
    assert ("child", "parent_id") in fk_cols
    assert "no_pk" in flags["empty_tables"]
