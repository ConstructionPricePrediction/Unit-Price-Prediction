from __future__ import annotations

import argparse
import errno
import json
import os
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from orchestrator.engine import OFF_TOPIC_REPLY, Decision, Orchestrator, Pricer
from orchestrator.llm import SlotExtractor
from orchestrator.model_runtime import (
    _default_gpu_layers,
    _default_threads,
)
from orchestrator.units import ItemUnitIndex


_STATE: dict[str, Any] = {
    "orchestrator": None,
    "error": None,
    "stage": "starting",
    "started_at": None,
}
_READY = threading.Event()
_SESSIONS: dict[str, Decision] = {}
_ESTIMATES: dict[str, tuple[str, Decision]] = {}
_MAX_STORED_ESTIMATES = 256
_INFER_LOCK = threading.Lock()


def _load_orchestrator() -> None:
    started_at = time.monotonic()
    _STATE["started_at"] = started_at

    def start_stage(stage: str) -> float:
        _STATE["stage"] = stage
        print(f"Loading {stage}...", flush=True)
        return time.monotonic()

    def finish_stage(stage: str, stage_started_at: float) -> None:
        elapsed = time.monotonic() - stage_started_at
        print(f"Loaded {stage} in {elapsed:.1f}s.", flush=True)

    try:
        default_threads = _default_threads()
        print(
            "LLM configuration: Gemma 3n E2B Q8 GGUF via llama.cpp; "
            f"context={os.environ.get('LLM_CONTEXT_SIZE', '4096')}, "
            f"threads={os.environ.get('LLM_THREADS', str(default_threads))}, "
            "gpu_layers="
            f"{os.environ.get('LLM_N_GPU_LAYERS', str(_default_gpu_layers()))}.",
            flush=True,
        )

        stage_started_at = start_stage("LLM")
        extractor = SlotExtractor()
        finish_stage("LLM", stage_started_at)

        stage_started_at = start_stage("item index")
        unit_index = ItemUnitIndex.load_or_build()
        finish_stage("item index", stage_started_at)

        stage_started_at = start_stage("price model")
        pricer = Pricer()
        finish_stage("price model", stage_started_at)

        _STATE["orchestrator"] = Orchestrator(
            extractor,
            unit_index=unit_index,
            pricer=pricer,
        )
        _STATE["stage"] = "ready"
        elapsed = time.monotonic() - started_at
        print(f"Models ready in {elapsed:.1f}s.", flush=True)
    except Exception as exc:
        _STATE["error"] = f"{type(exc).__name__}: {exc}"
        _STATE["stage"] = "error"
        print(f"Model loading failed: {_STATE['error']}", flush=True)
    finally:
        _READY.set()


DISTRICT_UNKNOWN = {None, ""}


def _clean_slots(decision: Decision) -> dict[str, Any]:
    slots = decision.slots or {}
    unit = decision.unit or slots.get("unit")

    location = decision.location or slots.get("district") or slots.get("region")
    return {
        "state": decision.state_name or slots.get("state"),
        "item": decision.matched_item or slots.get("item_description"),
        "quantity": decision.quantity
        if decision.quantity is not None
        else slots.get("quantity"),
        "unit": unit,
        "location": location,
        "location_label": decision.location_label or "location",
        "county": slots.get("county"),
        "letting_date": slots.get("letting_date"),
    }


def _fallback_text(decision: Decision) -> str:
    if decision.action == "refuse":
        if not (decision.slots or {}).get("in_scope"):
            return OFF_TOPIC_REPLY
        return f"I can't price that — {decision.reason}"
    if decision.action == "clarify":
        return decision.question or "Could you share a bit more detail?"
    if decision.estimate_basis == "historical_planning":
        total_low = decision.quantity * decision.low_estimate
        total_high = decision.quantity * decision.high_estimate
        return (
            f"Comparable awards suggest a planning range of "
            f"${decision.low_estimate:,.2f} to ${decision.high_estimate:,.2f} per "
            f"{decision.unit}, or ${total_low:,.2f} to ${total_high:,.2f} for "
            f"{decision.quantity:,.2f} {decision.unit}. {decision.warning}"
        )
    text = (
        f"The estimated unit price is ${decision.unit_price:,.2f} per {decision.unit}, "
        f"with a likely range of ${decision.low_estimate:,.2f} to "
        f"${decision.high_estimate:,.2f}."
    )
    if decision.assumption:
        text += f" ({decision.assumption})"
    return text


def _build_response(
    orchestrator: Orchestrator,
    session_id: str,
    decision: Decision,
    query: str,
    nearby_estimate_id: str | None = None,
) -> dict[str, Any]:
    del orchestrator, query
    reply = _fallback_text(decision)
    payload: dict[str, Any] = {
        "session_id": session_id,
        "action": decision.action,
        "reply": reply,
        "slots": _clean_slots(decision),
        "missing": decision.followup_slot,
    }
    if decision.help_url:
        payload["help_url"] = decision.help_url
        payload["help_label"] = decision.help_label or "Check source"
    if decision.action == "estimate":
        total = None
        if decision.quantity is not None and decision.unit_price is not None:
            total = round(decision.quantity * decision.unit_price, 2)
        total_low = None
        total_high = None
        if decision.quantity is not None and decision.low_estimate is not None:
            total_low = round(decision.quantity * decision.low_estimate, 2)
        if decision.quantity is not None and decision.high_estimate is not None:
            total_high = round(decision.quantity * decision.high_estimate, 2)
        payload["estimate"] = {
            "nearby_estimate_id": nearby_estimate_id,
            "unit_price": decision.unit_price,
            "low_estimate": decision.low_estimate,
            "high_estimate": decision.high_estimate,
            "unit": decision.unit,
            "quantity": decision.quantity,
            "total": total,
            "total_low": total_low,
            "total_high": total_high,
            "item": decision.matched_item,
            "state": decision.state_name,
            "location": decision.location,
            "location_label": decision.location_label,
            "assumption": decision.assumption,
            "typical_low": decision.typical_low,
            "typical_median": decision.typical_median,
            "typical_high": decision.typical_high,
            "qty_min": decision.qty_min,
            "qty_max": decision.qty_max,
            "warning": decision.warning,
            "estimate_basis": decision.estimate_basis,
        }
        if decision.warning:
            payload["warning"] = decision.warning
    elif decision.action == "clarify":
        payload["question"] = decision.question
    else:
        payload["reason"] = decision.reason
    return payload


def _handle_message(session_id: str, message: str) -> dict[str, Any]:
    orchestrator: Orchestrator = _STATE["orchestrator"]
    with _INFER_LOCK:
        pending = _SESSIONS.get(session_id)
        if pending is not None and pending.action == "clarify":
            decision = orchestrator.handle_followup(pending, message)
        else:
            decision = orchestrator.handle_query(message)
        if decision.action == "clarify":
            _SESSIONS[session_id] = decision
        else:
            _SESSIONS.pop(session_id, None)
        nearby_estimate_id = None
        if orchestrator.can_compare_nearby(decision):
            nearby_estimate_id = uuid.uuid4().hex
            _ESTIMATES[nearby_estimate_id] = (session_id, decision)
            while len(_ESTIMATES) > _MAX_STORED_ESTIMATES:
                _ESTIMATES.pop(next(iter(_ESTIMATES)))
        return _build_response(
            orchestrator,
            session_id,
            decision,
            message,
            nearby_estimate_id=nearby_estimate_id,
        )


def _handle_nearby_prices(session_id: str, estimate_id: str) -> dict[str, Any]:
    stored = _ESTIMATES.get(estimate_id)
    if stored is None or stored[0] != session_id:
        raise KeyError("estimate not found")
    orchestrator: Orchestrator = _STATE["orchestrator"]
    with _INFER_LOCK:
        result = orchestrator.cheaper_nearby_prices(stored[1])
    return {"estimate_id": estimate_id, **result}


def _clear_session(session_id: str) -> None:
    _SESSIONS.pop(session_id, None)
    for estimate_id, (owner_session_id, _) in list(_ESTIMATES.items()):
        if owner_session_id == session_id:
            _ESTIMATES.pop(estimate_id, None)


class Handler(BaseHTTPRequestHandler):
    server_version = "TxDOTAssistant/1.0"

    def _send(self, status: int, body: dict[str, Any]) -> None:
        data = json.dumps(body).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.end_headers()
        self.wfile.write(data)

    def _read_json(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length") or 0)
        if length == 0:
            return {}
        try:
            return json.loads(self.rfile.read(length) or b"{}")
        except json.JSONDecodeError:
            return {}

    def do_OPTIONS(self) -> None:
        self._send(204, {})

    def do_GET(self) -> None:
        if self.path.rstrip("/") == "/api/health":
            if not _READY.is_set():
                started_at = _STATE["started_at"]
                elapsed = (
                    round(time.monotonic() - started_at, 1)
                    if isinstance(started_at, float)
                    else 0.0
                )
                self._send(
                    200,
                    {
                        "status": "loading",
                        "stage": _STATE["stage"],
                        "elapsed_seconds": elapsed,
                    },
                )
            elif _STATE["error"]:
                self._send(200, {"status": "error", "error": _STATE["error"]})
            else:
                self._send(200, {"status": "ready"})
            return
        self._send(404, {"error": "not found"})

    def do_POST(self) -> None:
        route = self.path.rstrip("/")
        if route == "/api/reset":
            session_id = self._read_json().get("session_id")
            if session_id:
                _clear_session(session_id)
            self._send(200, {"ok": True})
            return

        if route not in {"/api/chat", "/api/nearby-prices"}:
            self._send(404, {"error": "not found"})
            return

        if not _READY.is_set():
            self._send(
                503, {"error": "The model is still warming up. Try again in a moment."}
            )
            return
        if _STATE["error"]:
            self._send(500, {"error": f"Model failed to load: {_STATE['error']}"})
            return

        body = self._read_json()
        if route == "/api/nearby-prices":
            raw_session_id = body.get("session_id")
            raw_estimate_id = body.get("estimate_id")
            session_id = (
                raw_session_id.strip() if isinstance(raw_session_id, str) else ""
            )
            estimate_id = (
                raw_estimate_id.strip() if isinstance(raw_estimate_id, str) else ""
            )
            if not session_id or not estimate_id:
                self._send(400, {"error": "session_id and estimate_id are required"})
                return
            try:
                self._send(200, _handle_nearby_prices(session_id, estimate_id))
            except KeyError:
                self._send(
                    404, {"error": "Estimate not found. Run the estimate again."}
                )
            except Exception as exc:
                self._send(500, {"error": f"{type(exc).__name__}: {exc}"})
            return

        message = (body.get("message") or "").strip()
        if not message:
            self._send(400, {"error": "message is required"})
            return
        session_id = body.get("session_id") or uuid.uuid4().hex

        try:
            self._send(200, _handle_message(session_id, message))
        except Exception as exc:
            self._send(500, {"error": f"{type(exc).__name__}: {exc}"})

    def log_message(self, *args: Any) -> None:
        return


def main() -> None:
    parser = argparse.ArgumentParser(description="Serve the TxDOT cost-estimation API.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    try:
        server = ThreadingHTTPServer((args.host, args.port), Handler)
    except OSError as exc:
        if exc.errno == errno.EADDRINUSE:
            raise SystemExit(
                f"Cannot start API: {args.host}:{args.port} is already in use."
            ) from None
        raise

    print(
        f"API listening on http://{args.host}:{args.port}  (GET /api/health, POST /api/chat)"
    )
    print(
        "Loading models in the background (LLM extractor, unit index, price model)..."
    )
    threading.Thread(target=_load_orchestrator, daemon=True).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down.")
        server.shutdown()


if __name__ == "__main__":
    main()
