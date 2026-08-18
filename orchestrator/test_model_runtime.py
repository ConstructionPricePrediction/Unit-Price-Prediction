from __future__ import annotations

import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from orchestrator.model_runtime import (
    _default_gpu_layers,
    _default_threads,
    _messages_for_gemma,
    generate_batch,
    load_model,
)
from orchestrator.llm import EXTRACT_SYSTEM, SlotExtractor


class _FakeLlama:
    def __init__(self):
        self.calls = []

    def create_chat_completion(self, **kwargs):
        self.calls.append(kwargs)
        return {"choices": [{"message": {"content": '{"state":"TX"}'}}]}


class _ReplyLlama:
    def __init__(self, replies):
        self.replies = iter(replies)
        self.calls = []

    def create_chat_completion(self, **kwargs):
        self.calls.append(kwargs)
        return {"choices": [{"message": {"content": next(self.replies)}}]}


def _extractor_with_replies(*replies):
    extractor = SlotExtractor.__new__(SlotExtractor)
    extractor.tokenizer = None
    extractor.model = _ReplyLlama(replies)
    extractor.max_new_tokens = 96
    return extractor


class GemmaRuntimeTests(unittest.TestCase):
    @patch("orchestrator.model_runtime.Llama")
    def test_model_enables_flash_attention(self, llama):
        with tempfile.NamedTemporaryFile() as model_file, patch.dict(
            os.environ,
            {
                "LLM_N_GPU_LAYERS": "0",
                "LLM_THREADS": "4",
                "LLM_BATCH_THREADS": "4",
            },
            clear=True,
        ):
            load_model(Path(model_file.name))

        self.assertTrue(llama.call_args.kwargs["flash_attn"])
        self.assertEqual(llama.call_args.kwargs["n_batch"], 1024)
        self.assertEqual(llama.call_args.kwargs["n_ubatch"], 1024)

    @patch("orchestrator.model_runtime.Llama")
    def test_model_batch_sizes_can_be_overridden(self, llama):
        with tempfile.NamedTemporaryFile() as model_file, patch.dict(
            os.environ,
            {
                "LLM_N_GPU_LAYERS": "0",
                "LLM_THREADS": "4",
                "LLM_BATCH_THREADS": "4",
                "LLM_BATCH_SIZE": "768",
                "LLM_UBATCH_SIZE": "256",
            },
            clear=True,
        ):
            load_model(Path(model_file.name))

        self.assertEqual(llama.call_args.kwargs["n_batch"], 768)
        self.assertEqual(llama.call_args.kwargs["n_ubatch"], 256)

    @patch("orchestrator.model_runtime._running_on_jetson", return_value=True)
    @patch("orchestrator.model_runtime.os.cpu_count", return_value=8)
    def test_jetson_defaults_use_all_eight_cpus_and_gpu(
        self, _cpu_count, _running_on_jetson
    ):
        self.assertEqual(_default_threads(), 8)
        self.assertEqual(_default_gpu_layers(), -1)

    @patch("orchestrator.model_runtime._running_on_jetson", return_value=True)
    @patch("orchestrator.model_runtime.os.cpu_count", return_value=12)
    def test_jetson_threads_are_capped_at_eight(
        self, _cpu_count, _running_on_jetson
    ):
        self.assertEqual(_default_threads(), 8)

    @patch("orchestrator.model_runtime._running_on_jetson", return_value=False)
    def test_non_jetson_defaults_remain_cpu_only(self, _running_on_jetson):
        self.assertEqual(_default_threads(), 4)
        self.assertEqual(_default_gpu_layers(), 0)

    def test_system_prompt_is_folded_into_first_user_message(self):
        messages = [
            {"role": "system", "content": "Extract JSON."},
            {"role": "user", "content": "Price asphalt."},
        ]

        result = _messages_for_gemma(messages)

        self.assertEqual(result, [
            {"role": "user", "content": "Extract JSON.\n\nPrice asphalt."}
        ])

    def test_json_generation_uses_constrained_output(self):
        model = _FakeLlama()

        result = generate_batch(
            None,
            model,
            [[{"role": "user", "content": "Extract."}]],
            64,
            json_output=True,
        )

        self.assertEqual(result, ['{"state":"TX"}'])
        self.assertEqual(
            model.calls[0]["response_format"],
            {"type": "json_object"},
        )
        self.assertEqual(model.calls[0]["temperature"], 0.0)

    def test_extraction_uses_unconstrained_sparse_json_fast_path(self):
        extractor = _extractor_with_replies(
            '{"in_scope":true,"item_is_specific":false,"state":"TX"}'
        )

        result = extractor.extract("Price asphalt in Texas")

        self.assertEqual(result["state"], "TX")
        self.assertEqual(len(extractor.model.calls), 1)
        self.assertNotIn("response_format", extractor.model.calls[0])
        self.assertEqual(extractor.model.calls[0]["max_tokens"], 96)

    def test_extraction_retries_invalid_json_with_constraint(self):
        extractor = _extractor_with_replies(
            "not valid JSON",
            '{"in_scope":true,"item_is_specific":false,"state":"TX"}',
        )

        result = extractor.extract("Price asphalt in Texas")

        self.assertEqual(result["state"], "TX")
        self.assertEqual(len(extractor.model.calls), 2)
        self.assertNotIn("response_format", extractor.model.calls[0])
        self.assertEqual(
            extractor.model.calls[1]["response_format"],
            {"type": "json_object"},
        )
        self.assertEqual(extractor.model.calls[1]["max_tokens"], 192)

    def test_extraction_prompt_requests_sparse_output(self):
        self.assertIn("never emit null keys", EXTRACT_SYSTEM)
        self.assertIn("Always include the booleans", EXTRACT_SYSTEM)
        self.assertLess(len(EXTRACT_SYSTEM), 3_500)
