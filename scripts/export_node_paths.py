"""The node path and routing decisions of every item in the pinned run, from its checkpoints.

Backs `make node-paths`. Reads the pinned run's thread database
(`evals/runs/threads_pinned.sqlite`) and writes `docs/traces/pinned_node_paths.json`: for each
of the 69 items, the ordered nodes the graph executed and the branch each conditional edge took.

How the path is recovered. LangGraph's sqlite saver stores, under each checkpoint, the writes of
the task that ran from it; a task that hands control to node X writes the channel
`branch:to:X`. The input step writes `branch:to:validate_input`, so the sequence of those
targets, in checkpoint order, is the node path. Only channel *names* are read — no state value
is deserialised. `finalize` routes to END, which writes no branch channel, so it is the last
target and nothing follows it.

What makes a path trusted rather than assumed:

* the checkpoints of a thread form one parent chain, and each step has at most one branch
  target (the graph has no fan-out) — otherwise it refuses;
* every hop, including START -> first node and last node -> END, is an edge of the compiled
  topology (`build_graph`, the same source `make graph` draws) — otherwise it refuses;
* a "routing decision" is a hop along an edge the topology marks conditional; fixed edges
  (plan -> retrieve, generate -> critique) are in the path but are not decisions.

Item ids are not in the database: threads are random ids. The mapping comes from the run
artifact (`evals/runs/v3_de699d68_pinned.json`), whose items each record their `thread_id`; the
two must cover exactly the same threads. Both files' sha256 are recorded in the output.

The guardrail fields come from the run artifact, not the database. The run file has no
stage field; it records the input guardrail's events, and the last input-stage event is the
one that decided. Its kind and detail are copied verbatim (`guardrail_event_kind`,
`guardrail_reason`, null when the event recorded no detail), and the stage is projected from
them by `input_decision` in `src/guardrails/decision.py` — the same table that produces the
API's `guardrail.stage`. An item
with no input-stage event, or one whose kind that table does not know, gets
`"guardrail_stage": null`: stated, not inferred.

The database is opened read-only and immutable, so reading it creates no `-wal`/`-shm` files
and cannot checkpoint into it; it refuses if a non-empty `-wal` sits beside it, since immutable
mode would not see what that file holds.

The output carries no generation date or clock reading: the two input sha256 values identify
what it was made from, so rerunning on any day over the same inputs writes the same bytes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

DEFAULT_DB = Path("evals/runs/threads_pinned.sqlite")
DEFAULT_RUN = Path("evals/runs/v3_de699d68_pinned.json")
DEFAULT_OUT = Path("docs/traces/pinned_node_paths.json")
EXPECTED_ITEMS = 69

BRANCH_PREFIX = "branch:to:"
START, END = "__start__", "__end__"


class ExportError(RuntimeError):
    """The database or the run artifact does not support a trustworthy path."""


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def topology() -> tuple[set[tuple[str, str]], set[tuple[str, str]]]:
    """(every edge, the conditional edges) of the compiled graph, as (source, target)."""
    from src.agent.graph import _TopologyOnlyService, build_graph

    drawn = build_graph(_TopologyOnlyService()).get_graph()  # type: ignore[arg-type]
    edges = {(e.source, e.target) for e in drawn.edges}
    conditional = {(e.source, e.target) for e in drawn.edges if e.conditional}
    return edges, conditional


def open_readonly(db: Path) -> sqlite3.Connection:
    wal = db.with_name(db.name + "-wal")
    if wal.exists() and wal.stat().st_size > 0:
        raise ExportError(f"{wal} is not empty; immutable mode would not see its contents")
    return sqlite3.connect(f"file:{db.resolve()}?mode=ro&immutable=1", uri=True)


def thread_paths(conn: sqlite3.Connection) -> dict[str, list[str]]:
    """thread_id -> the ordered node path, recovered from branch writes."""
    parent_of: dict[str, dict[str, str | None]] = defaultdict(dict)
    for thread_id, ns, checkpoint_id, parent_id in conn.execute(
        "SELECT thread_id, checkpoint_ns, checkpoint_id, parent_checkpoint_id FROM checkpoints"
    ):
        if ns != "":
            raise ExportError(f"thread {thread_id}: subgraph namespace {ns!r} not supported")
        parent_of[thread_id][checkpoint_id] = parent_id

    targets: dict[tuple[str, str], set[str]] = defaultdict(set)
    for thread_id, checkpoint_id, channel in conn.execute(
        "SELECT thread_id, checkpoint_id, channel FROM writes"
    ):
        if channel.startswith(BRANCH_PREFIX):
            targets[(thread_id, checkpoint_id)].add(channel.removeprefix(BRANCH_PREFIX))

    paths: dict[str, list[str]] = {}
    for thread_id, parents in parent_of.items():
        chain = _chain(thread_id, parents)
        path: list[str] = []
        for checkpoint_id in chain:
            step_targets = targets.get((thread_id, checkpoint_id), set())
            if len(step_targets) > 1:
                raise ExportError(
                    f"thread {thread_id} checkpoint {checkpoint_id}: "
                    f"{len(step_targets)} branch targets {sorted(step_targets)}"
                )
            path.extend(step_targets)
        paths[thread_id] = path
    return paths


def _chain(thread_id: str, parents: dict[str, str | None]) -> list[str]:
    """The thread's checkpoints, root first, refusing anything but one linear chain."""
    roots = [c for c, p in parents.items() if p is None]
    child_of: dict[str, str] = {}
    for checkpoint_id, parent_id in parents.items():
        if parent_id is None:
            continue
        if parent_id in child_of:
            raise ExportError(f"thread {thread_id}: checkpoint {parent_id} has two children")
        child_of[parent_id] = checkpoint_id
    if len(roots) != 1:
        raise ExportError(f"thread {thread_id}: {len(roots)} root checkpoints")
    chain = [roots[0]]
    while chain[-1] in child_of:
        chain.append(child_of[chain[-1]])
    if len(chain) != len(parents):
        raise ExportError(f"thread {thread_id}: {len(parents) - len(chain)} unchained checkpoints")
    return chain


def routing(
    thread_id: str,
    path: list[str],
    edges: set[tuple[str, str]],
    conditional: set[tuple[str, str]],
) -> list[dict[str, Any]]:
    """The conditional hops of a path, after checking every hop is a topology edge."""
    if not path:
        raise ExportError(f"thread {thread_id}: no node ran")
    hops = list(zip([START, *path], [*path, END], strict=True))
    for source, target in hops:
        if (source, target) not in edges:
            raise ExportError(f"thread {thread_id}: {source} -> {target} is not a graph edge")
    return [
        {"after_node_index": index - 1, "from": source, "to": target}
        for index, (source, target) in enumerate(hops)
        if (source, target) in conditional
    ]


def guardrail(record: dict[str, Any]) -> dict[str, Any]:
    """The input guardrail's recorded decision; stage null when no input-stage event exists.

    The reason is the deciding event's detail verbatim, null when it recorded none (the keyword
    fast path records none) — not `input_decision`'s reason, which falls back to text made
    from the event kind."""
    from src.agent.state import GuardrailEvent
    from src.guardrails.decision import _STAGES, input_decision

    events = [GuardrailEvent.model_validate(e) for e in record.get("guardrail_events", [])]
    input_events = [e for e in events if e.kind in _STAGES]
    if not input_events:
        return {
            "guardrail_stage": None,
            "guardrail_decision": None,
            "guardrail_event_kind": None,
            "guardrail_reason": None,
        }
    decision = input_decision(bool(record.get("guardrail_blocked")), events)
    deciding = input_events[-1]
    return {
        "guardrail_stage": decision.stage,
        "guardrail_decision": decision.decision,
        "guardrail_event_kind": deciding.kind,
        "guardrail_reason": deciding.detail or None,
    }


def build(db: Path, run: Path, expected_items: int = EXPECTED_ITEMS) -> dict[str, Any]:
    run_data = json.loads(run.read_text(encoding="utf-8"))
    items: dict[str, dict[str, Any]] = run_data["items"]
    if len(items) != expected_items:
        raise ExportError(f"{run}: {len(items)} items, expected {expected_items}")

    with open_readonly(db) as conn:
        paths = thread_paths(conn)

    by_thread = {record["thread_id"]: item_id for item_id, record in items.items()}
    if len(by_thread) != len(items):
        raise ExportError(f"{run}: two items share a thread_id")
    if set(by_thread) != set(paths):
        missing = sorted(set(by_thread) - set(paths))
        extra = sorted(set(paths) - set(by_thread))
        raise ExportError(f"threads differ: {len(missing)} not in {db}, {len(extra)} not in {run}")

    edges, conditional = topology()
    out_items: dict[str, Any] = {}
    for item_id, record in items.items():
        thread_id = record["thread_id"]
        path = paths[thread_id]
        out_items[item_id] = {
            "thread_id": thread_id,
            "status": record["status"],
            "path": path,
            "routing": routing(thread_id, path, edges, conditional),
            **guardrail(record),
        }

    return {
        "generated_by": "make node-paths (scripts/export_node_paths.py)",
        "source": {"path": db.as_posix(), "sha256": sha256(db)},
        "item_mapping": {"path": run.as_posix(), "sha256": sha256(run)},
        "n_items": len(out_items),
        "conditional_edges": sorted([list(edge) for edge in conditional]),
        "note": (
            "path = nodes executed, in order, recovered from LangGraph branch:to:<node> writes. "
            "routing = hops along conditional edges only; after_node_index indexes path. "
            "guardrail_stage is projected from the run file's recorded input-guardrail event by "
            "src/guardrails/decision.py; guardrail_event_kind is that event's kind, verbatim. "
            "The source database is gitignored; its sha256 identifies the file read."
        ),
        "items": out_items,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    parser.add_argument("--run", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--expected-items", type=int, default=EXPECTED_ITEMS)
    args = parser.parse_args(argv)

    try:
        result = build(args.db, args.run, args.expected_items)
    except ExportError as exc:
        print(f"node-paths: refused: {exc}", file=sys.stderr)
        return 2

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    digest = result["source"]["sha256"][:12]
    print(f"Wrote {args.out}: {result['n_items']} items from {args.db} ({digest})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
