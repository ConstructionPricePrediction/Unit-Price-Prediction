from __future__ import annotations

import json
import os
from pathlib import Path
import re
from typing import Any

from llama_cpp import Llama, llama_cpp


_JETSON_RELEASE_PATH = Path("/etc/nv_tegra_release")


def _running_on_jetson() -> bool:
    """Return whether this process is running on an NVIDIA Jetson host."""
    return _JETSON_RELEASE_PATH.is_file()


def _default_threads() -> int:
    if not _running_on_jetson():
        return 4
    return min(os.cpu_count() or 4, 8)


def _default_gpu_layers() -> int:
    return -1 if _running_on_jetson() else 0


def _positive_int(name: str, default: int) -> int:
    raw = os.environ.get(name, str(default))
    try:
        value = int(raw)
    except ValueError as error:
        raise ValueError(f"{name} must be an integer, got {raw!r}") from error
    if value <= 0:
        raise ValueError(f"{name} must be greater than zero, got {value}")
    return value


def load_model(model_path: Path) -> Llama:
    if not model_path.is_file():
        raise FileNotFoundError(f"GGUF model file not found: {model_path}")

    default_threads = _default_threads()
    gpu_layers = int(
        os.environ.get("LLM_N_GPU_LAYERS", str(_default_gpu_layers()))
    )
    if gpu_layers != 0 and not llama_cpp.llama_supports_gpu_offload():
        raise RuntimeError(
            "GPU offload was requested, but llama-cpp-python was built without "
            "CUDA support. On Jetson, run scripts/setup_jetson_uv.sh once, then "
            "start the API again with uv run python -m orchestrator.api."
        )

    return Llama(
        model_path=str(model_path),
        n_ctx=_positive_int("LLM_CONTEXT_SIZE", 4096),
        n_batch=_positive_int("LLM_BATCH_SIZE", 1024),
        n_ubatch=_positive_int("LLM_UBATCH_SIZE", 1024),
        n_threads=_positive_int("LLM_THREADS", default_threads),
        n_threads_batch=_positive_int("LLM_BATCH_THREADS", default_threads),
        n_gpu_layers=gpu_layers,
        flash_attn=True,
        seed=int(os.environ.get("LLM_SEED", "42")),
        verbose=os.environ.get("LLM_VERBOSE", "0").strip().lower()
        in {"1", "true", "yes", "on"},
    )


def extract_json(text: str) -> dict[str, Any] | None:
    text = text.strip()
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if fenced:
        text = fenced.group(1)
    start = text.find("{")
    if start == -1:
        return None
    depth = 0
    for index, character in enumerate(text[start:], start):
        if character == "{":
            depth += 1
        elif character == "}":
            depth -= 1
            if depth == 0:
                try:
                    parsed = json.loads(text[start : index + 1])
                except json.JSONDecodeError:
                    return None
                return parsed if isinstance(parsed, dict) else None
    return None


def _messages_for_gemma(messages: list[dict]) -> list[dict]:
    """Gemma has no system role, so fold it into the first user message."""
    if (
        len(messages) >= 2
        and messages[0].get("role") == "system"
        and messages[1].get("role") == "user"
    ):
        return [
            {
                "role": "user",
                "content": f"{messages[0]['content']}\n\n{messages[1]['content']}",
            },
            *messages[2:],
        ]
    return messages


def generate_batch(
    tokenizer,
    model: Llama,
    conversations: list[list[dict]],
    max_new_tokens: int,
    *,
    json_output: bool = False,
) -> list[str]:
    del tokenizer  # Kept in the interface so callers do not need model-specific code.
    replies: list[str] = []
    for messages in conversations:
        kwargs: dict[str, Any] = {}
        if json_output:
            kwargs["response_format"] = {"type": "json_object"}
        response = model.create_chat_completion(
            messages=_messages_for_gemma(messages),
            max_tokens=max_new_tokens,
            temperature=0.0,
            top_p=1.0,
            **kwargs,
        )
        content = response["choices"][0]["message"].get("content")
        replies.append(content if isinstance(content, str) else "")
    return replies
