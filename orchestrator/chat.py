from __future__ import annotations

from orchestrator.engine import OFF_TOPIC_REPLY, Decision, Orchestrator
from orchestrator.llm import SlotExtractor


def render(decision: Decision) -> str:
    if decision.action == "refuse":
        if not (decision.slots or {}).get("in_scope"):
            return OFF_TOPIC_REPLY
        return f"Sorry, I can't price that: {decision.reason}"
    if decision.action == "clarify":
        return decision.question or "Could you clarify?"
    if decision.estimate_basis == "historical_planning":
        total_low = decision.quantity * decision.low_estimate
        total_high = decision.quantity * decision.high_estimate
        lines = [
            f"Historical midpoint: ${decision.unit_price:,.2f} per {decision.unit}",
            (
                f"Planning range: ${decision.low_estimate:,.2f} - "
                f"${decision.high_estimate:,.2f} per {decision.unit}"
            ),
            f"Planning total: ${total_low:,.2f} - ${total_high:,.2f}",
        ]
    else:
        lines = [
            f"Estimated unit price: ${decision.unit_price:,.2f} per {decision.unit}",
            f"Likely range: ${decision.low_estimate:,.2f} - ${decision.high_estimate:,.2f}",
        ]
    if decision.matched_item:
        lines.append(f"Item: {decision.matched_item}")
    if decision.assumption:
        lines.append(f"Assumptions: {decision.assumption}")
    if decision.warning:
        lines.append(f"Caveat: {decision.warning}")
    return "\n".join(lines)


def main() -> None:
    print("Loading models (LLM extractor, unit index, price model)...")
    orchestrator = Orchestrator(SlotExtractor())
    print("Ready. Ask a TxDOT unit-price question (empty line to quit).\n")

    pending: Decision | None = None
    while True:
        try:
            prompt = "you (answer)> " if pending else "you> "
            text = input(prompt).strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not text:
            break
        if pending is not None:
            decision = orchestrator.handle_followup(pending, text)
        else:
            decision = orchestrator.handle_query(text)
        print(render(decision) + "\n")
        pending = decision if decision.action == "clarify" else None


if __name__ == "__main__":
    main()
