"""Pinned, offline Hugging Face chat reader for the shared reader protocol.

The reader is benchmark-only. It loads a causal language model and its own
tokenizer with ``local_files_only=True``, renders prompts through the
tokenizer's chat template, counts exactly the token IDs that generation
receives, and decodes greedily. It never downloads, never truncates a prompt,
and never sees dataset annotations: it receives only a question and ranked
evidence strings.
"""

from __future__ import annotations

from collections.abc import Sequence
import hashlib
import json
from pathlib import Path
import re
from typing import Any

from evicortex.providers.transformers import local_transformers_artifact_sha256

from .shared_reader import ReaderProtocol


READER_PROMPT_VERSION = "evicortex-equal-budget-reader-v1"
REFUSAL_TEXT = "I don't know."
SYSTEM_PROMPT = (
    "You answer questions about a user's past conversations with an assistant. "
    "Use only the evidence provided. Each evidence item shows the session date "
    "and the speaker. When facts changed over time, prefer the most recent "
    "evidence dated on or before the question date. If the evidence does not "
    "contain the answer, reply exactly: " + REFUSAL_TEXT + " "
    "Otherwise answer in one short sentence."
)
_COMMIT_PATTERN = re.compile(r"[0-9a-f]{40}")


def render_user_message(question: str, question_date: str, evidence: Sequence[str]) -> str:
    """Render the model-facing user turn. Identical for every condition."""

    lines = [f"Question date: {question_date}", "", "Evidence:"]
    if evidence:
        for index, passage in enumerate(evidence, start=1):
            lines.append(f"[{index}] {passage}")
    else:
        lines.append("(none)")
    lines.extend(("", f"Question: {question}", "Answer:"))
    return "\n".join(lines)


def prompt_template_sha256() -> str:
    """Hash the fixed instructions and an exemplar rendering for provenance."""

    exemplar = render_user_message("Q", "D", ("E1", "E2"))
    payload = json.dumps(
        {"version": READER_PROMPT_VERSION, "system": SYSTEM_PROMPT, "user": exemplar},
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class TransformersChatReader:
    """Greedy local chat reader whose counter matches its generator exactly."""

    def __init__(
        self,
        model_name_or_path: str,
        *,
        revision: str,
        local_artifact_sha256: str | None = None,
        max_new_tokens: int = 64,
        device: str = "cpu",
        dtype: str = "float32",
    ) -> None:
        if not isinstance(max_new_tokens, int) or isinstance(max_new_tokens, bool) or max_new_tokens < 1:
            raise ValueError("max_new_tokens must be a positive integer")
        local = Path(model_name_or_path).expanduser()
        if local.exists():
            if local_artifact_sha256 is None:
                raise ValueError("a local reader artifact requires local_artifact_sha256")
            observed = local_transformers_artifact_sha256(local)
            if observed != local_artifact_sha256:
                raise ValueError("local reader artifact digest does not match its pin")
        elif not _COMMIT_PATTERN.fullmatch(revision):
            raise ValueError("remote reader revision must be a pinned 40-character commit")

        import torch  # noqa: PLC0415 - optional dependency, loaded lazily
        from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: PLC0415

        common: dict[str, Any] = {"revision": revision, "local_files_only": True}
        self._torch = torch
        self._tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, **common)
        if not getattr(self._tokenizer, "chat_template", None):
            raise ValueError("the reader tokenizer has no chat template")
        self._model = AutoModelForCausalLM.from_pretrained(
            model_name_or_path,
            use_safetensors=True,
            torch_dtype=getattr(torch, dtype),
            **common,
        ).to(device)
        self._model.eval()
        self._device = device
        self.max_new_tokens = max_new_tokens
        context = getattr(self._model.config, "max_position_embeddings", None)
        self.context_window = int(context) if isinstance(context, int) else None
        template = self._tokenizer.chat_template
        self.identity = {
            "implementation": f"{__name__}.{type(self).__qualname__}",
            "model": str(model_name_or_path),
            "revision": revision,
            "local_artifact_sha256": local_artifact_sha256,
            "resolved_revision": getattr(self._model.config, "_commit_hash", None),
            "chat_template_sha256": hashlib.sha256(
                (template if isinstance(template, str) else json.dumps(template, sort_keys=True)).encode("utf-8")
            ).hexdigest(),
            "prompt_version": READER_PROMPT_VERSION,
            "prompt_template_sha256": prompt_template_sha256(),
            "decoding": {"strategy": "greedy", "max_new_tokens": max_new_tokens},
            "dtype": dtype,
            "device": device,
            "context_window": self.context_window,
        }

    def _ids(self, prompt: str) -> list[int]:
        # The chat template already inserted special tokens.
        return self._tokenizer(prompt, add_special_tokens=False)["input_ids"]

    def protocol(self, question_date: str) -> ReaderProtocol:
        """Bind the question date and return the shared reader protocol."""

        def render(question: str, evidence: tuple[str, ...]) -> str:
            messages = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": render_user_message(question, question_date, evidence)},
            ]
            return self._tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )

        def count(prompt: str) -> int:
            return len(self._ids(prompt))

        def generate(prompt: str) -> str:
            ids = self._ids(prompt)
            if self.context_window is not None and len(ids) + self.max_new_tokens > self.context_window:
                raise ValueError("prompt plus generation exceeds the reader context window")
            tensor = self._torch.tensor([ids], device=self._device)
            with self._torch.inference_mode():
                output = self._model.generate(
                    tensor,
                    attention_mask=self._torch.ones_like(tensor),
                    max_new_tokens=self.max_new_tokens,
                    do_sample=False,
                    pad_token_id=self._tokenizer.pad_token_id or self._tokenizer.eos_token_id,
                )
            return self._tokenizer.decode(output[0][len(ids):], skip_special_tokens=True).strip()

        return ReaderProtocol(render=render, count_tokens=count, generate=generate)


__all__ = [
    "READER_PROMPT_VERSION",
    "REFUSAL_TEXT",
    "SYSTEM_PROMPT",
    "TransformersChatReader",
    "prompt_template_sha256",
    "render_user_message",
]
