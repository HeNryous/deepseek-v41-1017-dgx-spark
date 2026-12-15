# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import os

import numpy as np
import torch

from vllm.sampling_params import SamplingParams
from vllm.v1.sample.ops.topk_topp_sampler import apply_top_k_top_p
from vllm.v1.worker.gpu.buffer_utils import UvaBackedTensor
from vllm.v1.worker.gpu.sample.gumbel import apply_temperature
from vllm.v1.worker.gpu.sample.min_p import apply_min_p

NO_LOGPROBS = -1


# patch 0097 (dsv41, TEST): near-tie draft acceptance, after
# github.com/rsvbitrix/spark-ds41f-near-tie-acceptance. Level k: a greedy (one-hot)
# draft token x is accepted outright when the target gives it at least k times the
# probability of the target's best token, p(x) >= k * max_v p(v), with p taken from
# the processed logits (the distribution the request samples from: after temperature,
# top-k/top-p/min-p, penalties, logit bias and grammar mask). Otherwise the row is
# verified exactly as before. k = 0 is off.
#   VLLM_DSV41_NEAR_TIE_K=k    engine-wide level, 0 < k <= 1. Unset, 0 or invalid = off.
#   VLLM_DSV41_NEAR_TIE_REQ=1  a request may name its own level (0 = exact) with
#                              vllm_xargs {"near_tie_k": k}. Without this switch the
#                              request field is ignored.
# Both are read once per process, at import. With both unset no per-request level
# exists (SamplingStates.near_tie_k is None) and verification takes the unpatched
# kernel specialization.
def near_tie_level(value: object) -> float:
    """The level in (0, 1], or 0.0 (off) for anything else. Never raises."""
    if isinstance(value, bool):
        return 0.0
    try:
        k = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError, OverflowError):
        return 0.0
    # A NaN fails both comparisons.
    return k if 0.0 < k <= 1.0 else 0.0


NEAR_TIE_K_RAW = os.environ.get("VLLM_DSV41_NEAR_TIE_K", "")
NEAR_TIE_K = near_tie_level(NEAR_TIE_K_RAW.strip() or "0")
NEAR_TIE_REQ = os.environ.get("VLLM_DSV41_NEAR_TIE_REQ", "0").strip() == "1"
NEAR_TIE_ENABLED = NEAR_TIE_K > 0.0 or NEAR_TIE_REQ
NEAR_TIE_XARG = "near_tie_k"
_NP_INT64_MIN = np.iinfo(np.int64).min
_NP_INT64_MAX = np.iinfo(np.int64).max


class SamplingStates:
    def __init__(self, max_num_reqs: int, vocab_size: int):
        self.max_num_reqs = max_num_reqs
        self.vocab_size = vocab_size

        self.temperature = UvaBackedTensor(max_num_reqs, dtype=torch.float32)
        self.top_k = UvaBackedTensor(max_num_reqs, dtype=torch.int32)
        self.top_p = UvaBackedTensor(max_num_reqs, dtype=torch.float32)
        self.min_p = UvaBackedTensor(max_num_reqs, dtype=torch.float32)
        self.seeds = UvaBackedTensor(max_num_reqs, dtype=torch.int64)
        # Tracks whether `seed` was set explicitly by the user, so callers
        # can fall back from RNG paths that don't honor per-request seeds.
        self.seeds_set = np.zeros(max_num_reqs, dtype=bool)
        # patch 0097: near-tie level of each request, 0 = exact verification.
        # None when the switch is off: nothing is allocated, written or read.
        self.near_tie_k: UvaBackedTensor | None = None
        if NEAR_TIE_ENABLED:
            self.near_tie_k = UvaBackedTensor(max_num_reqs, dtype=torch.float32)

        # Initialize top_k and top_p manually because 0 is an invalid value for them.
        self.top_k.np.fill(self.vocab_size)
        self.top_k.copy_to_uva()
        self.top_p.np.fill(1.0)
        self.top_p.copy_to_uva()

        self.num_logprobs = np.empty(self.max_num_reqs, dtype=np.int32)
        # -1 means no logprobs are requested.
        self.num_logprobs.fill(NO_LOGPROBS)

    def add_request(self, req_idx: int, sampling_params: SamplingParams) -> bool:
        temperature = sampling_params.temperature
        top_k = sampling_params.top_k
        top_p = sampling_params.top_p
        min_p = sampling_params.min_p

        self.temperature.np[req_idx] = temperature
        self.top_p.np[req_idx] = top_p
        if top_k <= 0 or top_k > self.vocab_size:
            top_k = self.vocab_size
        self.top_k.np[req_idx] = top_k
        self.min_p.np[req_idx] = min_p

        seed = sampling_params.seed
        self.seeds_set[req_idx] = seed is not None
        if seed is None:
            seed = np.random.randint(_NP_INT64_MIN, _NP_INT64_MAX)
        self.seeds.np[req_idx] = seed

        if self.near_tie_k is not None:
            # patch 0097. Always written, so a reused slot never keeps an old level.
            near_tie_k = NEAR_TIE_K
            if NEAR_TIE_REQ and sampling_params.extra_args:
                requested = sampling_params.extra_args.get(NEAR_TIE_XARG)
                if requested is not None:
                    near_tie_k = near_tie_level(requested)
            self.near_tie_k.np[req_idx] = near_tie_k

        num_logprobs = sampling_params.logprobs
        if num_logprobs is None:
            num_logprobs = NO_LOGPROBS
        elif num_logprobs == -1:
            num_logprobs = self.vocab_size
        self.num_logprobs[req_idx] = num_logprobs

        return temperature != 0.0 and (
            temperature != 1.0
            or min_p != 0.0
            or top_k != self.vocab_size
            or top_p != 1.0
        )

    def apply_staged_writes(self) -> None:
        self.temperature.copy_to_uva()
        self.top_p.copy_to_uva()
        self.top_k.copy_to_uva()
        self.min_p.copy_to_uva()
        self.seeds.copy_to_uva()
        if self.near_tie_k is not None:
            self.near_tie_k.copy_to_uva()

    def apply_temperature(
        self,
        logits: torch.Tensor,
        expanded_idx_mapping: torch.Tensor,
        idx_mapping_np: np.ndarray,
    ) -> None:
        temp_np = self.temperature.np[idx_mapping_np]
        if np.all((temp_np == 0.0) | (temp_np == 1.0)):
            # No request requires temperature. Skip the kernel launch.
            return

        apply_temperature(logits, expanded_idx_mapping, self.temperature.gpu)

    def apply_min_p(
        self,
        logits: torch.Tensor,
        expanded_idx_mapping: torch.Tensor,
        idx_mapping_np: np.ndarray,
    ) -> None:
        if np.all(self.min_p.np[idx_mapping_np] == 0.0):
            # No request uses min_p. Skip the kernel launch.
            return
        apply_min_p(logits, expanded_idx_mapping, self.min_p.gpu)

    def get_top_k_top_p(
        self, expanded_idx_mapping: torch.Tensor, idx_mapping_np: np.ndarray
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        do_top_k = np.any(self.top_k.np[idx_mapping_np] != self.vocab_size)
        do_top_p = np.any(self.top_p.np[idx_mapping_np] != 1.0)
        top_k = self.top_k.gpu[expanded_idx_mapping] if do_top_k else None
        top_p = self.top_p.gpu[expanded_idx_mapping] if do_top_p else None
        return top_k, top_p

    def apply_top_k_top_p(
        self,
        logits: torch.Tensor,
        expanded_idx_mapping: torch.Tensor,
        idx_mapping_np: np.ndarray,
    ) -> torch.Tensor:
        top_k, top_p = self.get_top_k_top_p(expanded_idx_mapping, idx_mapping_np)
        if top_k is None and top_p is None:
            return logits
        return apply_top_k_top_p(logits, top_k, top_p)

    def any_greedy(self, idx_mapping_np: np.ndarray) -> bool:
        return bool(np.any(self.temperature.np[idx_mapping_np] == 0.0))

    def any_near_tie(self, idx_mapping_np: np.ndarray) -> bool:
        """patch 0097: does any request of this batch use near-tie acceptance?"""
        if self.near_tie_k is None:
            return False
        return bool(np.any(self.near_tie_k.np[idx_mapping_np] > 0.0))

    def any_explicit_seed(self, idx_mapping_np: np.ndarray) -> bool:
        return bool(np.any(self.seeds_set[idx_mapping_np]))

    def max_num_logprobs(self, idx_mapping_np: np.ndarray) -> int:
        return int(np.max(self.num_logprobs[idx_mapping_np]))
