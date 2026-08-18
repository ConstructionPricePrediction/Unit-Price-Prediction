from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

from benchmark.run_hf_model import BENCHMARK_PATH, followup_answer
from orchestrator.engine import Decision, Orchestrator
from orchestrator.llm import SlotExtractor

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = (
    REPO_ROOT
    / "benchmark"
    / "results"
    / "orchestrator-phi4-mini-xgb"
    / "predictions.jsonl"
)


def decision_to_turn(decision: Decision) -> dict[str, Any]:
    return {
        "action": decision.action,
        "unit_price": decision.unit_price,
        "unit": decision.unit,
        "assumption": decision.assumption,
        "followup_slot": decision.followup_slot,
        "question": decision.question,
        "reason": decision.reason,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark the orchestrator.")
    parser.add_argument("--benchmark", type=Path, default=BENCHMARK_PATH)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=4)
    args = parser.parse_args()

    rows = [
        json.loads(line)
        for line in args.benchmark.read_text(encoding="utf-8").splitlines()
    ]
    if args.limit:
        rows = rows[: args.limit]
    args.out.parent.mkdir(parents=True, exist_ok=True)

    done: set[str] = set()
    if args.out.exists():
        for line in args.out.read_text(encoding="utf-8").splitlines():
            try:
                done.add(json.loads(line)["query_id"])
            except (json.JSONDecodeError, KeyError):
                continue
    todo = [row for row in rows if row["query_id"] not in done]
    print(
        f"{len(rows)} rows, {len(done)} already done, {len(todo)} to run -> {args.out}"
    )
    if not todo:
        return

    print("Loading LLM extractor, unit index, and price model...")

    orchestrator = Orchestrator(SlotExtractor(), default_state="TX")

    start = time.time()
    with args.out.open("a", encoding="utf-8") as sink:
        for batch_start in range(0, len(todo), args.batch_size):
            batch = todo[batch_start : batch_start + args.batch_size]
            slot_sets = orchestrator.extractor.extract_batch(
                [row["query"] for row in batch], batch_size=args.batch_size
            )
            decisions = [orchestrator.decide(slots) for slots in slot_sets]

            merge_items, merge_indices = [], []
            for index, (row, decision) in enumerate(zip(batch, decisions)):
                if (
                    row["stratum"] == "missing_slots"
                    and decision.action == "clarify"
                    and decision.followup_slot == row["expected_followup"]
                ):
                    merge_items.append(
                        (decision.slots, decision.question or "", followup_answer(row))
                    )
                    merge_indices.append(index)
            turn2_decisions: dict[int, Decision] = {}
            if merge_items:
                merged_slots = orchestrator.extractor.merge_batch(
                    merge_items, batch_size=args.batch_size
                )
                for index, slots in zip(merge_indices, merged_slots):
                    turn2_decisions[index] = orchestrator.decide(slots)

            for index, (row, decision) in enumerate(zip(batch, decisions)):
                record = {
                    "query_id": row["query_id"],
                    "stratum": row["stratum"],
                    "turn1_raw": json.dumps(decision.slots, ensure_ascii=False),
                    "turn1": decision_to_turn(decision),
                    "turn2_raw": None,
                    "turn2": None,
                }
                if index in turn2_decisions:
                    record["turn2_raw"] = json.dumps(
                        turn2_decisions[index].slots, ensure_ascii=False
                    )
                    record["turn2"] = decision_to_turn(turn2_decisions[index])
                sink.write(json.dumps(record, ensure_ascii=False) + "\n")
            sink.flush()

            n_done = batch_start + len(batch)
            rate = n_done / (time.time() - start)
            print(
                f"{n_done}/{len(todo)} rows | {rate:.2f} rows/s | "
                f"eta {(len(todo) - n_done) / max(rate, 1e-9) / 60:.1f} min",
                flush=True,
            )

    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
