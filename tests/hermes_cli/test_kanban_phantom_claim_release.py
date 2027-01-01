"""Tests: early release of ``running`` claims that have no live worker.

Incident (2027-01-01 kanban sweep): a task was claimed, its worker never
started, and the claim still held one of the host's ``max_in_progress: 4``
slots for ~76 minutes — until ``claim_expires`` — starving every other board.
Every early reclaim path missed it: ``_reclaim_dead_workers`` filters on
``worker_pid IS NOT NULL``, ``reconcile_orphaned_running`` needs NULL claim
bookkeeping, ``detect_stale_running`` is off by default.

``kbd.detect_phantom_claims`` closes that gap, and these tests pin BOTH
directions: the phantom shape is released inside one heartbeat window, and
every shape that could still have a worker behind it — a live recorded pid, a
live matching process, any heartbeat, a young claim, a foreign-host claim, a
failed process lookup — is preserved untouched.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kbd


@pytest.fixture
def kanban_home(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_KANBAN_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    db_path = kb.kanban_db_path(board="default")
    kb._INITIALIZED_PATHS.discard(str(db_path.resolve()))
    kb.init_db()
    return home


@pytest.fixture
def conn(kanban_home):
    with kbc.connect() as c:
        yield c


def _host_prefix() -> str:
    return kb._claimer_id().split(":", 1)[0]


def _claim_phantom(conn, *, title: str = "phantom", age_seconds: int = 900,
                   claimer: str | None = None):
    """Claim a task, then rewind the attempt's start so it is past one heartbeat window.

    Returns ``(task_id, run_id, claim_lock)``. ``claim_expires`` stays in the
    FUTURE (the default 15-minute TTL vs. a 15-minute rewind keeps it there for
    the default window), which is the point: the release must happen before the
    claim would have expired on its own.
    """
    tid = kb.create_task(conn, title=title, assignee="w")
    task = kb.claim_task(conn, tid, claimer=claimer or f"{_host_prefix()}:A")
    assert task is not None
    run_id = task.current_run_id
    conn.execute("UPDATE task_runs SET started_at = started_at - ? WHERE id = ?",
                 (age_seconds, run_id))
    conn.execute("UPDATE tasks SET started_at = started_at - ? WHERE id = ?",
                 (age_seconds, tid))
    conn.commit()
    row = conn.execute("SELECT claim_lock, claim_expires FROM tasks WHERE id = ?",
                       (tid,)).fetchone()
    return tid, run_id, row["claim_lock"]


def _state(conn, tid):
    return conn.execute(
        "SELECT status, claim_lock, claim_expires, worker_pid, current_run_id, "
        "       consecutive_failures, last_failure_error "
        "FROM tasks WHERE id = ?", (tid,),
    ).fetchone()


def _last_run(conn, tid):
    return conn.execute(
        "SELECT status, outcome, error FROM task_runs WHERE task_id = ? "
        "ORDER BY id DESC LIMIT 1", (tid,),
    ).fetchone()


def _events(conn, tid, kind):
    return conn.execute(
        "SELECT payload FROM task_events WHERE task_id = ? AND kind = ? ORDER BY id",
        (tid, kind),
    ).fetchall()


# ---------------------------------------------------------------------------
# 1. The phantom shape is released early
# ---------------------------------------------------------------------------

def test_phantom_claim_is_released_before_it_expires(conn):
    tid, _run_id, lock = _claim_phantom(conn)
    assert _state(conn, tid)["claim_expires"] > int(time.time()), (
        "fixture must leave the claim unexpired — the release has to be EARLY"
    )

    released = kbd.detect_phantom_claims(conn, process_probe=lambda t, r: set())
    conn.commit()

    assert released == [tid]
    row = _state(conn, tid)
    assert row["status"] == "ready"
    assert row["claim_lock"] is None and row["claim_expires"] is None
    assert row["worker_pid"] is None and row["current_run_id"] is None

    run = _last_run(conn, tid)
    assert (run["status"], run["outcome"]) == ("spawn_failed", "spawn_failed")
    assert "phantom claim" in run["error"]

    ev = json.loads(_events(conn, tid, "phantom_claim")[-1]["payload"])
    assert ev["reason"] == "phantom_claim"
    assert ev["claim_lock"] == lock
    assert ev["retry_status"] == "ready"
    assert ev["heartbeat_window_seconds"] == kbd.DEFAULT_PHANTOM_CLAIM_WINDOW_SECONDS


def test_phantom_release_counts_the_attempt(conn):
    """A spawn that produced nothing IS a worker failure: without the counter a
    broken spawn would respawn every tick forever."""
    tid, _run_id, _lock = _claim_phantom(conn)
    kbd.detect_phantom_claims(conn, process_probe=lambda t, r: set())
    conn.commit()
    row = _state(conn, tid)
    assert row["consecutive_failures"] == 1
    assert "phantom claim" in row["last_failure_error"]


def test_phantom_release_at_failure_limit_one_blocks_the_task(conn):
    tid, _run_id, _lock = _claim_phantom(conn)
    kbd.detect_phantom_claims(conn, failure_limit=1, process_probe=lambda t, r: set())
    conn.commit()
    assert tid in kbd.detect_phantom_claims._last_auto_blocked
    assert _state(conn, tid)["status"] == "blocked"


def test_window_override_and_disable(kanban_home, conn, monkeypatch):
    tid, _run_id, _lock = _claim_phantom(conn, age_seconds=120)

    # Younger than the default window, older than the override: releases.
    assert kbd.detect_phantom_claims(conn, heartbeat_window_seconds=60,
                                     process_probe=lambda t, r: set()) == [tid]

    tid2, _r2, _l2 = _claim_phantom(conn, title="second", age_seconds=120)
    monkeypatch.setenv("HERMES_KANBAN_PHANTOM_CLAIM_WINDOW_SECONDS", "0")
    assert kbd._resolve_phantom_claim_window_seconds() == 0
    assert kbd.detect_phantom_claims(conn, process_probe=lambda t, r: set()) == []
    assert _state(conn, tid2)["status"] == "running"
    monkeypatch.setenv("HERMES_KANBAN_PHANTOM_CLAIM_WINDOW_SECONDS", "60")
    assert kbd._resolve_phantom_claim_window_seconds() == 60


# ---------------------------------------------------------------------------
# 2. Every shape that could still have a worker is preserved
# ---------------------------------------------------------------------------

def test_live_recorded_worker_pid_is_preserved(conn):
    """The run recorded a spawn pid and that process is alive → worker exists."""
    tid, run_id, lock = _claim_phantom(conn)
    kb._append_event(conn, tid, "spawned", {"pid": os.getpid()}, run_id=run_id)
    conn.commit()

    assert kbd.detect_phantom_claims(conn, process_probe=lambda t, r: set()) == []
    row = _state(conn, tid)
    assert row["status"] == "running" and row["claim_lock"] == lock


def test_dead_recorded_worker_pid_does_not_hold_the_claim(conn):
    """The recorded spawn pid exited without adopting → still phantom."""
    tid, run_id, _lock = _claim_phantom(conn)
    kb._append_event(conn, tid, "spawned", {"pid": 2_000_000_000}, run_id=run_id)
    conn.commit()

    assert kbd.detect_phantom_claims(conn, process_probe=lambda t, r: set()) == [tid]


def test_live_matching_worker_process_is_preserved(conn, caplog):
    """No recorded pid, but a live worker process carries this task's tags."""
    tid, _run_id, lock = _claim_phantom(conn)

    assert kbd.detect_phantom_claims(conn, process_probe=lambda t, r: {4242}) == []
    row = _state(conn, tid)
    assert row["status"] == "running" and row["claim_lock"] == lock
    assert "match the claim" in caplog.text


def test_process_lookup_failure_is_conservative(conn):
    """``None`` = the process table could not be attributed. Missing evidence is
    refusal, not permission: the claim stays."""
    tid, _run_id, lock = _claim_phantom(conn)

    assert kbd.detect_phantom_claims(conn, process_probe=lambda t, r: None) == []
    row = _state(conn, tid)
    assert row["status"] == "running" and row["claim_lock"] == lock


def test_recent_heartbeat_preserves_the_claim(conn):
    tid, _run_id, lock = _claim_phantom(conn)
    conn.execute("UPDATE tasks SET last_heartbeat_at = ? WHERE id = ?",
                 (int(time.time()) - 30, tid))
    conn.commit()

    assert kbd.detect_phantom_claims(conn, process_probe=lambda t, r: set()) == []
    row = _state(conn, tid)
    assert row["status"] == "running" and row["claim_lock"] == lock


def test_claim_inside_heartbeat_window_is_preserved(conn):
    """A worker may legitimately be PID-less and heartbeat-less while booting."""
    tid, _run_id, lock = _claim_phantom(conn, age_seconds=30)

    assert kbd.detect_phantom_claims(conn, process_probe=lambda t, r: set()) == []
    row = _state(conn, tid)
    assert row["status"] == "running" and row["claim_lock"] == lock


def test_recorded_worker_pid_is_left_to_the_crash_sweep(conn):
    """worker_pid set → the crash sweep owns it (and can signal the process)."""
    tid, _run_id, lock = _claim_phantom(conn)
    conn.execute("UPDATE tasks SET worker_pid = 2000000000 WHERE id = ?", (tid,))
    conn.commit()

    assert kbd.detect_phantom_claims(conn, process_probe=lambda t, r: set()) == []
    assert _state(conn, tid)["claim_lock"] == lock


def test_foreign_host_claim_is_preserved(conn):
    """Another host's claim: its processes are unreadable here, so never judge."""
    tid, _run_id, lock = _claim_phantom(conn, claimer="some-other-host:1")
    assert not lock.startswith(_host_prefix())

    assert kbd.detect_phantom_claims(conn, process_probe=lambda t, r: set()) == []
    row = _state(conn, tid)
    assert row["status"] == "running" and row["claim_lock"] == lock


def test_broken_claim_bookkeeping_is_left_to_the_reconciler(conn):
    """NULL claim_expires is ``reconcile_orphaned_running``'s shape, not this one."""
    tid, _run_id, _lock = _claim_phantom(conn)
    conn.execute("UPDATE tasks SET claim_expires = NULL WHERE id = ?", (tid,))
    conn.commit()

    assert kbd.detect_phantom_claims(conn, process_probe=lambda t, r: set()) == []
    assert _state(conn, tid)["status"] == "running"


def test_owner_admission_fence_holds_the_claim(conn, monkeypatch):
    """An unsettled owner admission outranks a tick-local probe (no double run)."""
    tid, _run_id, lock = _claim_phantom(conn)
    monkeypatch.setattr(
        "hermes_cli.kanban_owner_recovery.owner_reclaim_blocked", lambda c, t: True,
    )

    assert kbd.detect_phantom_claims(conn, process_probe=lambda t, r: set()) == []
    row = _state(conn, tid)
    assert row["status"] == "running" and row["claim_lock"] == lock


# ---------------------------------------------------------------------------
# 2b. The live-process probe itself (not the injected stub)
# ---------------------------------------------------------------------------

def _spawn_tagged_worker(task_id: str, run_id):
    """A real child process shaped like a dispatcher-spawned worker: its argv
    carries the worker-client module and its environment carries the claim tags
    ``_default_spawn`` stamps. Caller must terminate it."""
    env = dict(os.environ)
    env["HERMES_KANBAN_TASK"] = task_id
    if run_id is not None:
        env["HERMES_KANBAN_RUN_ID"] = str(run_id)
    return subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(60)",
         "-m", "hermes_cli.kanban_worker_client"],
        env=env,
    )


def test_probe_finds_a_live_worker_tagged_for_the_claim(conn):
    tid, run_id, lock = _claim_phantom(conn)
    proc = _spawn_tagged_worker(tid, run_id)
    try:
        assert kbd._live_claim_worker_pids(tid, run_id) == {proc.pid}
        assert kbd.detect_phantom_claims(conn) == []
        row = _state(conn, tid)
        assert row["status"] == "running" and row["claim_lock"] == lock
    finally:
        proc.terminate()
        proc.wait(timeout=30)


def test_probe_ignores_a_worker_of_another_attempt(conn):
    """A live worker tagged for a DIFFERENT run of the same card is not this claim."""
    tid, run_id, _lock = _claim_phantom(conn)
    proc = _spawn_tagged_worker(tid, (run_id or 0) + 5000)
    try:
        assert kbd._live_claim_worker_pids(tid, run_id) == set()
        assert kbd.detect_phantom_claims(conn) == [tid]
    finally:
        proc.terminate()
        proc.wait(timeout=30)


def test_probe_ignores_unrelated_processes(conn):
    tid, run_id, _lock = _claim_phantom(conn)
    proc = _spawn_tagged_worker("t_somebody_else", run_id)
    try:
        assert kbd._live_claim_worker_pids(tid, run_id) == set()
    finally:
        proc.terminate()
        proc.wait(timeout=30)


def test_probe_returns_none_when_the_environment_is_unreadable(monkeypatch):
    """An attributed-but-unreadable worker yields None (refusal), never an empty set."""
    import psutil

    class _Proc:
        def __init__(self):
            self.info = {"pid": os.getpid(), "cmdline": ["python", "kanban_worker_client"]}

        def environ(self):
            raise psutil.AccessDenied(pid=self.info["pid"])

    monkeypatch.setattr(psutil, "process_iter", lambda *a, **k: iter([_Proc()]))
    assert kbd._live_claim_worker_pids("t_x", 1) is None


# ---------------------------------------------------------------------------
# 3. Tick wiring: the freed slot admits work, healthy claims survive
# ---------------------------------------------------------------------------

class _NoPressure:
    def __call__(self, sample=None):
        return "unknown"


def _tick(conn, monkeypatch, spawns, **kwargs):
    monkeypatch.setattr(kbd, "_memory_pressure_level", _NoPressure())
    return kbd.dispatch_once(
        conn,
        spawn_fn=lambda task, workspace, board=None: (spawns.append(task.id), 4242)[1],
        failure_limit=2,
        **kwargs,
    )


def test_tick_releases_phantom_slot_and_admits_ready_work(
    conn, monkeypatch, all_assignees_spawnable,
):
    """The incident, end to end: one phantom claim consumed the whole host budget,
    so nothing spawned. After the sweep the same tick spawns the ready task."""
    phantom, _run_id, _lock = _claim_phantom(conn, title="phantom")
    # Higher priority so the waiting card deterministically wins the one freed slot
    # (otherwise the released card is itself the oldest ready row and re-claims it).
    ready = kb.create_task(conn, title="waiting", assignee="w",
                           initial_status="running", priority=10)
    conn.commit()
    monkeypatch.setattr(kbd, "_live_claim_worker_pids", lambda t, r: set())

    spawns: list[str] = []
    res = _tick(conn, monkeypatch, spawns, max_in_progress=1)
    conn.commit()

    assert res.phantom_claims == [phantom]
    assert _state(conn, phantom)["status"] == "ready"
    assert spawns == [ready], (
        "the freed slot must be filled by this same tick: "
        f"nonspawnable={res.skipped_nonspawnable} unassigned={res.skipped_unassigned} "
        f"guarded={res.respawn_guarded} profile_capped={res.skipped_per_profile_capped} "
        f"locked={res.skipped_locked} pressure={res.memory_pressure}"
    )


def test_tick_leaves_a_healthy_claim_alone(
    conn, monkeypatch, all_assignees_spawnable,
):
    """Non-expired claim with a live worker + a fresh heartbeat: untouched, and it
    correctly keeps its slot, so a waiting card does NOT spawn beside it."""
    live = os.getpid()
    tid = kb.create_task(conn, title="healthy", assignee="w")
    task = kb.claim_task(conn, tid, claimer=f"{_host_prefix()}:B")
    kbd._set_worker_pid(conn, tid, live, run_id=task.current_run_id)
    kbd.heartbeat_worker(conn, tid, note="working", expected_run_id=task.current_run_id)
    waiting = kb.create_task(conn, title="waiting", assignee="w", initial_status="running")
    conn.commit()
    before = _state(conn, tid)

    spawns: list[str] = []
    res = _tick(conn, monkeypatch, spawns, max_in_progress=1)
    conn.commit()

    after = _state(conn, tid)
    assert res.phantom_claims == [] and res.crashed == [] and spawns == []
    assert _state(conn, waiting)["status"] == "ready", (
        f"a live worker's slot must not be stolen: {res.phantom_claims} {res.crashed}"
    )
    assert after["status"] == "running"
    assert after["claim_lock"] == before["claim_lock"]
    assert after["worker_pid"] == live
    assert after["consecutive_failures"] == 0


def test_phantom_release_keeps_a_review_task_in_review(conn):
    """The release event carries the run's lane, so a later resume returns to
    ``review`` rather than the ready lane."""
    tid, _run_id, _lock = _claim_phantom(conn)
    kb._append_event(conn, tid, "phantom_claim", {"retry_status": "review"})
    conn.commit()
    assert kb._resume_status_from_events(conn, tid) == "review"


def test_process_probe_tags_the_worker_client_env():
    """The probe's match key is what ``_default_spawn`` actually stamps into the child."""
    import inspect

    src = inspect.getsource(kbd._default_spawn)
    assert 'env["HERMES_KANBAN_TASK"] = task.id' in src
    assert 'env["HERMES_KANBAN_RUN_ID"] = str(task.current_run_id)' in src
    assert kbd._WORKER_CLIENT_PROCESS_TAG in inspect.getsource(kbd._worker_argv)
