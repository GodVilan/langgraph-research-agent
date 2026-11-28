"""`make node-paths` (scripts/export_node_paths.py), against synthetic checkpoint databases.

No test reads `evals/runs/threads_pinned.sqlite` (gitignored): each builds a database with the
LangGraph sqlite saver's two tables and only the rows the export reads, plus a run file mapping
item ids to threads. The topology is the real compiled graph, so an edge test fails if the
graph changes under the export.
"""

from __future__ import annotations

import json
import random
import sqlite3
import sys
from pathlib import Path
from typing import Any

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from scripts.export_node_paths import main  # noqa: E402

MAIN_PATH = ["validate_input", "plan", "retrieve", "generate", "critique", "finalize"]
BLOCKED_PATH = ["validate_input", "finalize"]

SCHEMA = """
CREATE TABLE checkpoints (
    thread_id TEXT NOT NULL, checkpoint_ns TEXT NOT NULL DEFAULT '',
    checkpoint_id TEXT NOT NULL, parent_checkpoint_id TEXT, type TEXT,
    checkpoint BLOB, metadata BLOB,
    PRIMARY KEY (thread_id, checkpoint_ns, checkpoint_id));
CREATE TABLE writes (
    thread_id TEXT NOT NULL, checkpoint_ns TEXT NOT NULL DEFAULT '',
    checkpoint_id TEXT NOT NULL, task_id TEXT NOT NULL, idx INTEGER NOT NULL,
    channel TEXT NOT NULL, type TEXT, value BLOB,
    PRIMARY KEY (thread_id, checkpoint_ns, checkpoint_id, task_id, idx));
"""


def thread_rows(
    thread_id: str, path: list[str]
) -> tuple[list[tuple[str, str, str | None]], list[tuple[str, str, str, int, str]]]:
    """Checkpoint and write rows as LangGraph lays them out for a run along ``path``.

    Checkpoint i holds the writes of the task that ran from it: the input step (i=0) routes to
    path[0]; the task from checkpoint i runs path[i-1] and routes to path[i]. The last node
    (finalize -> END) writes no branch channel, and the final checkpoint holds no writes.
    Checkpoint ids sort in *reverse* of chain order, so only the parent links give the order.
    """
    n = len(path) + 1
    ids = [f"{thread_id}-cp{n - i:02d}" for i in range(n)]
    checkpoints = [(thread_id, ids[i], ids[i - 1] if i else None) for i in range(n)]
    writes = []
    for i in range(n - 1):
        task = f"task{i}"
        writes.append((thread_id, ids[i], task, 0, "answer"))  # a state channel: ignored
        if i < len(path):
            writes.append((thread_id, ids[i], task, 1, f"branch:to:{path[i]}"))
    return checkpoints, writes


def write_db(
    path: Path,
    checkpoints: list[tuple[str, str, str | None]],
    writes: list[tuple[str, str, str, int, str]],
) -> None:
    rng = random.Random(0)
    checkpoints, writes = list(checkpoints), list(writes)
    rng.shuffle(checkpoints)  # table order carries no meaning
    rng.shuffle(writes)
    with sqlite3.connect(path) as conn:
        conn.executescript(SCHEMA)
        conn.executemany(
            "INSERT INTO checkpoints (thread_id, checkpoint_id, parent_checkpoint_id) "
            "VALUES (?, ?, ?)",
            checkpoints,
        )
        conn.executemany(
            "INSERT INTO writes (thread_id, checkpoint_id, task_id, idx, channel) "
            "VALUES (?, ?, ?, ?, ?)",
            writes,
        )
    conn.close()


def event(kind: str, severity: str = "info", detail: str = "") -> dict[str, Any]:
    return {"kind": kind, "severity": severity, "node": "validate_input", "detail": detail}


def write_run(path: Path, items: dict[str, dict[str, Any]]) -> None:
    path.write_text(json.dumps({"scope_classifier_pinned": True, "items": items}))


def item(thread_id: str, events: list[dict[str, Any]], blocked: bool = False) -> dict[str, Any]:
    return {
        "thread_id": thread_id,
        "status": "guardrail_blocked" if blocked else "completed",
        "guardrail_blocked": blocked,
        "guardrail_events": events,
    }


def export(tmp_path: Path, n: int) -> tuple[int, dict[str, Any] | None]:
    out = tmp_path / "out.json"
    code = main(
        [
            "--db",
            str(tmp_path / "threads.sqlite"),
            "--run",
            str(tmp_path / "run.json"),
            "--out",
            str(out),
            "--expected-items",
            str(n),
        ]
    )
    return code, (json.loads(out.read_text()) if out.exists() else None)


def standard_fixture(tmp_path: Path) -> None:
    """Three items: main path (fast path), retrieved twice (classifier pass), blocked."""
    paths = {
        "t-main": MAIN_PATH,
        "t-twice": ["validate_input", "plan", "retrieve", "retrieve", *MAIN_PATH[3:]],
        "t-block": BLOCKED_PATH,
    }
    cps: list[tuple[str, str, str | None]] = []
    ws: list[tuple[str, str, str, int, str]] = []
    for thread_id, path in paths.items():
        c, w = thread_rows(thread_id, path)
        cps += c
        ws += w
    write_db(tmp_path / "threads.sqlite", cps, ws)
    write_run(
        tmp_path / "run.json",
        {
            "sp-001": item("t-main", [event("scope_keyword_fastpath")]),
            "sp-002": item("t-twice", [event("scope_classifier_pass", detail="about ML")]),
            "sp-026": item(
                "t-block", [event("out_of_scope", "block", "about medicine")], blocked=True
            ),
        },
    )


def test_path_rebuilt_from_ordered_branch_writes(tmp_path: Path) -> None:
    standard_fixture(tmp_path)
    code, out = export(tmp_path, 3)
    assert code == 0 and out is not None
    assert out["items"]["sp-001"]["path"] == MAIN_PATH
    assert out["items"]["sp-002"]["path"] == [
        "validate_input",
        "plan",
        "retrieve",
        "retrieve",
        "generate",
        "critique",
        "finalize",
    ]
    assert out["items"]["sp-026"]["path"] == BLOCKED_PATH


def test_decisions_are_conditional_hops_only(tmp_path: Path) -> None:
    standard_fixture(tmp_path)
    _, out = export(tmp_path, 3)
    assert out is not None
    hops = [(d["from"], d["to"]) for d in out["items"]["sp-001"]["routing"]]
    # plan -> retrieve and generate -> critique are fixed edges: in the path, not decisions.
    assert hops == [
        ("validate_input", "plan"),
        ("retrieve", "generate"),
        ("critique", "finalize"),
    ]
    assert [d["after_node_index"] for d in out["items"]["sp-001"]["routing"]] == [0, 2, 4]
    twice = [(d["from"], d["to"]) for d in out["items"]["sp-002"]["routing"]]
    assert ("retrieve", "retrieve") in twice
    assert [(d["from"], d["to"]) for d in out["items"]["sp-026"]["routing"]] == [
        ("validate_input", "finalize")
    ]


def test_guardrail_stage_from_recorded_event(tmp_path: Path) -> None:
    standard_fixture(tmp_path)
    _, out = export(tmp_path, 3)
    assert out is not None
    fast, cls, block = (out["items"][i] for i in ("sp-001", "sp-002", "sp-026"))
    assert (fast["guardrail_stage"], fast["guardrail_reason"]) == ("keyword_fastpath", None)
    assert (cls["guardrail_stage"], cls["guardrail_reason"]) == ("scope_classifier", "about ML")
    assert block["guardrail_stage"] == "scope_classifier"
    assert block["guardrail_decision"] == "refused"
    assert block["guardrail_event_kind"] == "out_of_scope"


def test_guardrail_stage_null_when_not_recorded(tmp_path: Path) -> None:
    c, w = thread_rows("t1", MAIN_PATH)
    write_db(tmp_path / "threads.sqlite", c, w)
    write_run(tmp_path / "run.json", {"sp-001": item("t1", [])})
    code, out = export(tmp_path, 1)
    assert code == 0 and out is not None
    assert out["items"]["sp-001"]["guardrail_stage"] is None


def test_output_is_byte_identical_and_carries_no_date(tmp_path: Path) -> None:
    standard_fixture(tmp_path)
    export(tmp_path, 3)
    first = (tmp_path / "out.json").read_bytes()
    export(tmp_path, 3)
    assert (tmp_path / "out.json").read_bytes() == first
    out = json.loads(first)
    assert not {"generated_on", "generated_at"} & set(out)
    assert len(out["source"]["sha256"]) == 64 and len(out["item_mapping"]["sha256"]) == 64


def test_hop_off_the_compiled_graph_exits_2(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # validate_input -> generate skips plan and retrieve: not an edge of the graph.
    c, w = thread_rows("t1", ["validate_input", "generate", "critique", "finalize"])
    write_db(tmp_path / "threads.sqlite", c, w)
    write_run(tmp_path / "run.json", {"sp-001": item("t1", [event("scope_keyword_fastpath")])})
    code, out = export(tmp_path, 1)
    assert code == 2 and out is None
    assert "validate_input -> generate is not a graph edge" in capsys.readouterr().err


def test_branched_thread_exits_2(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    c, w = thread_rows("t1", MAIN_PATH)
    root = next(cp for cp in c if cp[2] is None)
    c.append(("t1", "t1-fork", root[1]))  # a second child of the root: two histories
    write_db(tmp_path / "threads.sqlite", c, w)
    write_run(tmp_path / "run.json", {"sp-001": item("t1", [event("scope_keyword_fastpath")])})
    code, out = export(tmp_path, 1)
    assert code == 2 and out is None
    assert f"checkpoint {root[1]} has two children" in capsys.readouterr().err


@pytest.mark.parametrize("run_thread", ["t-other", None])
def test_thread_sets_differ_exits_2(
    tmp_path: Path, run_thread: str | None, capsys: pytest.CaptureFixture[str]
) -> None:
    c1, w1 = thread_rows("t1", MAIN_PATH)
    c2, w2 = thread_rows("t2", BLOCKED_PATH)
    write_db(tmp_path / "threads.sqlite", c1 + c2, w1 + w2)
    items = {"sp-001": item("t1", [event("scope_keyword_fastpath")])}
    if run_thread is not None:
        # same count, one thread the database does not hold
        items["sp-002"] = item(run_thread, [event("scope_keyword_fastpath")])
    # with None: the database holds t2, the run file does not mention it
    write_run(tmp_path / "run.json", items)
    code, out = export(tmp_path, len(items))
    assert code == 2 and out is None
    assert "threads differ" in capsys.readouterr().err
