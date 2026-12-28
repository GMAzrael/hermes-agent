"""Regression tests: the worker board fence fails LOUD on a conflicting or
unknown ``board=`` (t_570cc5b6, plan: t_09bfac81 board-param-fix-plan.md).

Before the fix, ``_board_path`` silently substituted the pinned board for a
fenced worker's explicit ``board=`` (5ec6baa isolation), so a cross-board
read looked like ``task not found`` and a cross-board ``kanban_create``
landed on the worker's own board. It also silently materialized
``boards/<slug>/`` for a nonexistent slug. The fence itself is deliberate
and stays; what changed is the contract: conflicting/unknown boards are
refused with an actionable error.

Cases 2 and 3 are the negative control: they must FAIL against the pre-fix
resolver (silent pin substitution), which is what lets this file prove it
would have caught the original defect.
"""
from __future__ import annotations

import json
import os
import sqlite3
from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb


@pytest.fixture(autouse=True)
def _isolated_home(monkeypatch, tmp_path):
    """Hermetic kanban home with boards A and B; no fence env yet."""
    for var in (
        "HERMES_KANBAN_DB", "HERMES_KANBAN_BOARD", "HERMES_KANBAN_TASK",
        "HERMES_KANBAN_RUN_ID", "HERMES_DELEGATED_CHILD_CONTEXT",
        "HERMES_KANBAN_WORKSPACES_ROOT", "HERMES_KANBAN_ATTACHMENTS_ROOT",
    ):
        monkeypatch.delenv(var, raising=False)
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_KANBAN_HOME", str(tmp_path / "kbhome"))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kb._INITIALIZED_PATHS.clear()
    kb.init_db()
    kb.create_board("board-a")
    kb.create_board("board-b")
    return tmp_path


def _board_db(slug: str) -> Path:
    """Physical DB path for a slug, computed without consulting fence env."""
    return Path(os.environ["HERMES_KANBAN_HOME"]) / "kanban" / "boards" / slug / "kanban.db"


def _task_titles(db_path: Path) -> list[str]:
    conn = sqlite3.connect(f"{db_path.resolve().as_uri()}?mode=ro", uri=True)
    try:
        return [r[0] for r in conn.execute("SELECT title FROM tasks").fetchall()]
    finally:
        conn.close()


@pytest.fixture
def worker_env(monkeypatch):
    """Emulate a dispatcher-spawned worker fenced to board-a."""
    pinned = _board_db("board-a")
    monkeypatch.setenv("HERMES_KANBAN_BOARD", "board-a")
    monkeypatch.setenv("HERMES_KANBAN_DB", str(pinned))
    monkeypatch.setenv("HERMES_KANBAN_TASK", "t_fence01")
    monkeypatch.setenv("HERMES_KANBAN_RUN_ID", "1")
    return pinned


# Case 1: a fenced worker targeting its OWN pinned board still resolves.
def test_worker_same_board_resolves_to_pin(worker_env):
    assert kb.kanban_db_path(board="board-a") == worker_env


# Case 2 (negative control — fails pre-fix): a fenced worker passing another
# board gets a loud conflict error naming BOTH boards, and board-b is not
# touched. Pre-fix this silently resolved to board-a's pin.
def test_worker_conflicting_board_raises_naming_both_boards(worker_env):
    with pytest.raises(ValueError) as excinfo:
        kb.kanban_db_path(board="board-b")
    msg = str(excinfo.value)
    assert "board-b" in msg and "board-a" in msg, f"error must name both boards: {msg!r}"
    assert _task_titles(_board_db("board-b")) == [], "conflicting call must not touch board-b"


# Case 3 (negative control — fails pre-fix): the tool surface renders the
# conflict as a structured error, not the misleading ``task not found``.
def test_tool_show_conflicting_board_is_structured_conflict_error(worker_env):
    from tools import kanban_tools as kt

    out = kt._handle_show({"task_id": "t_fence01", "board": "board-b"})
    d = json.loads(out)
    assert "error" in d, f"expected structured error, got {out!r}"
    assert "conflicts" in d["error"], f"expected conflict wording, got {d['error']!r}"
    assert "task not found" not in d["error"].lower()


# Case 4: an explicit slug naming no existing board fails loud (unpinned
# caller) and materializes no ``boards/<slug>/`` directory.
def test_unpinned_unknown_board_raises_and_creates_nothing():
    with pytest.raises(ValueError, match="does not exist"):
        kb.kanban_db_path(board="ghost-slug")
    assert not (Path(os.environ["HERMES_KANBAN_HOME"]) / "kanban" / "boards" / "ghost-slug").exists()


# Case 5 (negative control — fails pre-fix): a fenced worker's cross-board
# create is refused and board-b gains no row. Pre-fix the card silently
# landed on the worker's own board (the orphan t_ba060d9b failure mode).
def test_worker_cross_board_create_refused_and_second_board_untouched(worker_env):
    from tools import kanban_tools as kt

    out = kt._handle_create({"title": "cross-board probe", "assignee": "x", "board": "board-b"})
    d = json.loads(out)
    assert "error" in d and "conflicts" in d["error"], f"expected refusal, got {out!r}"
    assert _task_titles(_board_db("board-b")) == [], "board-b must have no new row"
    assert "cross-board probe" not in _task_titles(worker_env), (
        "refused create must not land on the worker's pinned board either"
    )