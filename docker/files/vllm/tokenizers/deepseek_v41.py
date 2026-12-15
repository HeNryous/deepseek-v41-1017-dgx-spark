# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import copy
import json
import os
import re
import threading
from array import array
from collections import OrderedDict
from typing import Any

from transformers import TokenizersBackend

from vllm.entrypoints.chat_utils import ChatCompletionMessageParam

from .deepseek_v41_encoding import (
    ASSISTANT_SP_TOKEN,
    IMAGE_PLACEHOLDER,
    REASONING_EFFORT_MAPPINGS,
    USER_SP_TOKEN,
    encode_messages,
    eos_token,
)
from .hf import HfTokenizer, get_cached_tokenizer
from .protocol import TokenizerLike

# --- dsv41 patch 0096 (after spark-ds41f #973): segment token cache -------------------------------
# The rendered prompt is cut immediately after every <eos> and immediately before every <User> /
# <Assistant> spelling; each piece is tokenized on its own and the ids are concatenated. This gives
# the same ids as tokenizing the whole prompt if (checked once per tokenizer in _segments_safe):
#   - the three delimiters are added tokens, no added token contains "<" after its first character and
#     none has a delimiter as a proper prefix -> no added-token match can start before a cut and end
#     after it, and the match at a delimiter is the delimiter itself;
#   - no added token has lstrip/rstrip/single_word -> a match never depends on or consumes its neighbours;
#   - the normalizer is empty and the pre-tokenizer/model are applied per text section between added
#     tokens (no Metaspace / prefix space, BPE without dropout) -> a cut at an added token changes no section;
#   - no truncation/padding is configured.
# If any condition fails, or VLLM_DSV41_SEGMENT_CACHE_MB=0, the v32 path (one encode of the whole
# prompt) is used. Pieces are encoded one after another on the calling thread (no encode_batch, no
# additional threads). The cache is an LRU bounded by an upper estimate of its memory (4 bytes per
# character + 4 bytes per token + 160 bytes per entry); a piece above a quarter of the budget is not kept.
_SEGMENT_CACHE_ENV = "VLLM_DSV41_SEGMENT_CACHE_MB"
_SEGMENT_CACHE_DEFAULT_MB = 64
_SEGMENT_CUT_RE = re.compile(
    "|".join(re.escape(t) for t in (eos_token, USER_SP_TOKEN, ASSISTANT_SP_TOKEN))
)


def _segment_cache_budget() -> int:
    """Cache budget in bytes; 0 switches the segment path off."""
    raw = os.environ.get(_SEGMENT_CACHE_ENV, "")
    try:
        mb = float(raw) if raw.strip() else float(_SEGMENT_CACHE_DEFAULT_MB)
    except ValueError:
        mb = float(_SEGMENT_CACHE_DEFAULT_MB)
    if not (0 < mb <= 4096):
        return 0
    return int(mb * 1024 * 1024)


def _split_prompt_segments(prompt: str) -> list[str]:
    """Pieces of ``prompt`` (concatenation == prompt), cut after <eos> and before <User>/<Assistant>."""
    cuts = []
    for match in _SEGMENT_CUT_RE.finditer(prompt):
        cuts.append(match.end() if match.group() == eos_token else match.start())
    pieces = []
    start = 0
    for cut in cuts:
        if cut > start:
            pieces.append(prompt[start:cut])
            start = cut
    if start < len(prompt):
        pieces.append(prompt[start:])
    return pieces


def _segments_safe(tokenizer: Any) -> bool:
    """True if piecewise tokenization is provably the same as whole-prompt tokenization."""
    try:
        backend = getattr(tokenizer, "backend_tokenizer", None)
        if backend is None:
            return False
        spec = json.loads(backend.to_str())
        delimiters = (eos_token, USER_SP_TOKEN, ASSISTANT_SP_TOKEN)
        added = spec.get("added_tokens") or []
        spellings = {a["content"] for a in added}
        if set(spellings) != set(tokenizer.get_added_vocab()):
            return False
        if not all(d in spellings for d in delimiters):
            return False
        if any(a.get("lstrip") or a.get("rstrip") or a.get("single_word") for a in added):
            return False
        if any("<" in s[1:] for s in spellings):
            return False
        if any(s != d and s.startswith(d) for s in spellings for d in delimiters):
            return False
        normalizer = spec.get("normalizer")
        if normalizer not in (None, {"type": "Sequence", "normalizers": []}):
            return False
        pre = json.dumps(spec.get("pre_tokenizer"))
        if "Metaspace" in pre or '"add_prefix_space": true' in pre:
            return False
        model = spec.get("model") or {}
        if model.get("type") != "BPE" or model.get("dropout") is not None:
            return False
        if spec.get("truncation") is not None or spec.get("padding") is not None:
            return False
        # Self-check on a prompt that has every kind of cut and text on both sides of each.
        probe = (
            "<｜begin▁of▁sentence｜>S y\n " + USER_SP_TOKEN + " a<b 12345 ｜DSML｜ \n\n"
            + ASSISTANT_SP_TOKEN + "</think> x " + eos_token + "  " + eos_token + USER_SP_TOKEN
            + USER_SP_TOKEN + "é 漢字 <" + ASSISTANT_SP_TOKEN + "<think>"
        )
        whole = list(backend.encode(probe, add_special_tokens=False).ids)
        pieces = _split_prompt_segments(probe)
        if "".join(pieces) != probe:
            return False
        joined: list[int] = []
        for piece in pieces:
            joined.extend(backend.encode(piece, add_special_tokens=False).ids)
        return joined == whole and whole == list(
            tokenizer.encode(probe, add_special_tokens=False)
        )
    except Exception:
        return False


class _SegmentCache:
    """Thread-safe LRU: prompt piece -> token ids, bounded by estimated bytes."""

    def __init__(self, budget: int) -> None:
        self.budget = budget
        self.used = 0
        self.hits = 0
        self.misses = 0
        self._data: OrderedDict[str, array] = OrderedDict()
        self._lock = threading.Lock()

    @staticmethod
    def cost(piece: str, n_ids: int) -> int:
        return 4 * len(piece) + 4 * n_ids + 160

    def get_many(self, pieces: list[str]) -> dict[str, Any]:
        found: dict[str, Any] = {}
        with self._lock:
            for piece in pieces:
                ids = self._data.get(piece)
                if ids is not None:
                    self._data.move_to_end(piece)
                    found[piece] = ids
            self.hits += len(found)
            self.misses += len(pieces) - len(found)
        return found

    def put(self, piece: str, ids: array) -> None:
        cost = self.cost(piece, len(ids))
        if cost > self.budget // 4:
            return
        with self._lock:
            if piece in self._data:
                return
            self._data[piece] = ids
            self.used += cost
            while self.used > self.budget and self._data:
                old, old_ids = self._data.popitem(last=False)
                self.used -= self.cost(old, len(old_ids))

    def __len__(self) -> int:
        return len(self._data)
# --- end of dsv41 patch 0096 block ------------------------------------------------------------------


def _normalize_messages(
    messages: list[ChatCompletionMessageParam],
) -> list[dict[str, Any]]:
    # dsv41 patch 0096 (spark-ds41f #973): shallow copy per message instead of a deepcopy of the whole
    # conversation; only top-level keys of the copies are assigned below and in apply_chat_template.
    result = [dict(message) for message in messages]
    for message in result:
        role = message.get("role")
        if role not in ("system", "developer", "user", "assistant", "tool"):
            raise ValueError(f"Invalid role: {role}")
        if "reasoning" in message:
            message["reasoning_content"] = message["reasoning"]
        content = message.get("content")
        if isinstance(content, list):
            parts = []
            for block in content:
                part_type = block.get("type")
                if part_type in ("text", "input_text", "output_text"):
                    parts.append(block.get("text", ""))
                elif part_type in ("image_url", "input_image", "image_pil"):
                    parts.append(IMAGE_PLACEHOLDER)
                else:
                    raise ValueError(
                        "DeepSeek V4.1 supports text and image content only; "
                        f"got {part_type!r}"
                    )
            message["content"] = "\n\n".join(parts)
    return result


def get_deepseek_v41_tokenizer(tokenizer: HfTokenizer) -> HfTokenizer:
    """Wrap an HF tokenizer with the V4.1 prompt encoder."""
    wrapped = copy.copy(tokenizer)
    added_vocab = tokenizer.get_added_vocab()
    # dsv41 patch 0096: segment token cache (see the block at the top of this file).
    segment_budget = _segment_cache_budget()
    segment_cache = (
        _SegmentCache(segment_budget)
        if segment_budget and isinstance(tokenizer, TokenizersBackend) and _segments_safe(tokenizer)
        else None
    )
    backend_tokenizer = getattr(tokenizer, "backend_tokenizer", None)

    def encode_prompt_segments(tok_self: Any, prompt: str) -> list[int] | None:
        """ids of ``prompt`` via cached pieces, or None if the whole-prompt path must be used."""
        if (
            segment_cache is None
            or getattr(tok_self, "split_special_tokens", False)
            or backend_tokenizer.truncation is not None
            or backend_tokenizer.padding is not None
            or getattr(backend_tokenizer, "encode_special_tokens", False)
        ):
            return None
        pieces = _split_prompt_segments(prompt)
        known = segment_cache.get_many(pieces)
        ids: list[int] = []
        for piece in pieces:
            piece_ids = known.get(piece)
            if piece_ids is None:
                piece_ids = array(
                    "i", backend_tokenizer.encode(piece, add_special_tokens=False).ids
                )
                known[piece] = piece_ids
                segment_cache.put(piece, piece_ids)
            ids.extend(piece_ids)
        return ids

    class _DeepseekV41Tokenizer(tokenizer.__class__):  # type: ignore
        def apply_chat_template(
            self,
            messages: list[ChatCompletionMessageParam],
            tools: list[dict[str, Any]] | None = None,
            **kwargs,
        ) -> str | list[int]:
            # The generic renderer's conversation has already flattened text
            # parts with '\n'. V4.1 encodes the original messages with '\n\n'.
            conversation = _normalize_messages(messages)
            if tools:
                system = next((m for m in conversation if m["role"] == "system"), None)
                if system is None:
                    system = {"role": "system", "content": ""}
                    conversation.insert(0, system)
                system["tools"] = tools

            thinking = bool(kwargs.get("thinking") or kwargs.get("enable_thinking"))
            if "thinking" not in kwargs and "enable_thinking" not in kwargs:
                thinking = True
            effort = kwargs.get("reasoning_effort")
            if effort == "none":
                thinking = False
                effort = None
            if effort is None:
                effort = "high"
            if not (
                (type(effort) is int and 1 <= effort <= 100)
                or (isinstance(effort, str) and effort in REASONING_EFFORT_MAPPINGS)
            ):
                raise ValueError(
                    "DeepSeek V4.1 reasoning_effort must be low, high, xhigh, max, "
                    "or an integer within [1, 100] in chat_template_kwargs"
                )

            prompt = encode_messages(
                conversation,
                thinking_mode="thinking" if thinking else "chat",
                drop_thinking=kwargs.get("drop_thinking", True),
                reasoning_effort=effort,
            )
            if kwargs.get("tokenize", True):
                tokenizer_kwargs = {
                    key: kwargs[key]
                    for key in ("truncation", "max_length")
                    if key in kwargs
                }
                if not tokenizer_kwargs:
                    segment_ids = encode_prompt_segments(self, prompt)
                    if segment_ids is not None:
                        return segment_ids
                return self.encode(prompt, add_special_tokens=False, **tokenizer_kwargs)
            return prompt

        def num_special_tokens_to_add(self) -> int:
            return len(self.encode(""))

        def get_added_vocab(self) -> dict[str, int]:
            return added_vocab.copy()

        def __reduce__(self):
            return get_deepseek_v41_tokenizer, (tokenizer,)

    wrapped._dsv41_segment_cache = segment_cache
    _DeepseekV41Tokenizer.__name__ = f"DSV41{tokenizer.__class__.__name__}"
    wrapped.__class__ = _DeepseekV41Tokenizer
    return wrapped


class DeepseekV41Tokenizer(TokenizerLike):
    @classmethod
    def from_pretrained(cls, *args, **kwargs) -> HfTokenizer:
        tokenizer = TokenizersBackend.from_pretrained(*args, **kwargs)
        return get_cached_tokenizer(get_deepseek_v41_tokenizer(tokenizer))
