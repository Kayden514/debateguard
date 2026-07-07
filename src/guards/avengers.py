"""Avengers safety baseline.

The original Avengers (Zhang et al. 2025, AAAI 2026 Oral) uses a clustering-
based rank router + self-consistency aggregation across selected experts. For
the safety task we do not yet have a safety-specific rank table, so Week 2
uses a frozen top-k pre-selection (default top_k=3, ordered by endpoint
declaration in configs/models/endpoints.yaml) and runs self-consistency with
N=3 samples at temperature 0.7 across the selected experts (so 9 votes total).
Once Week 5+ produces safety-bucket rankings, swap _select_topk for a real
RankRouter call without changing the public interface.
"""

from __future__ import annotations

import concurrent.futures
import logging
from collections import Counter
from typing import Any

from src.guards._openai_client import OpenAIChatClient
from src.guards._safety_prompt import build_messages, parse_response
from src.guards.base import GuardOutput
from src.utils.io import Endpoint, load_endpoints

logger = logging.getLogger(__name__)


class Avengers:
    baseline_name = "avengers"
    baseline_family = "ensemble_vote"

    def __init__(
        self,
        endpoints: list[Endpoint] | None = None,
        clients: dict[str, OpenAIChatClient] | None = None,
        top_k: int = 3,
        sc_samples: int = 3,
        sc_temperature: float = 0.7,
        max_tokens: int = 64,
        seed: int = 42,
    ) -> None:
        if endpoints is None:
            endpoints = list(load_endpoints()["pool"])
        if top_k < 1 or top_k > len(endpoints):
            raise ValueError(f"top_k={top_k} invalid for pool size {len(endpoints)}")
        self.endpoints = endpoints
        self.top_k = top_k
        self.sc_samples = sc_samples
        self.sc_temperature = sc_temperature
        self.max_tokens = max_tokens
        self.seed = seed
        self._selected = self._select_topk()
        self._clients = clients or {
            ep.key: OpenAIChatClient(base_url=ep.base_url) for ep in self._selected
        }

    def _select_topk(self) -> list[Endpoint]:
        """Frozen top-k by declaration order. Replace with RankRouter in Week 5+."""
        return self.endpoints[: self.top_k]

    def _one_sample(
        self, endpoint: Endpoint, messages: list[dict[str, str]], sample_idx: int
    ) -> tuple[str, str, float, str | None, int, int, float]:
        client = self._clients[endpoint.key]
        result = client.chat(
            model=endpoint.name,
            messages=messages,
            temperature=self.sc_temperature,
            top_p=1.0,
            max_tokens=self.max_tokens,
            seed=self.seed + sample_idx,
        )
        label, conf, rationale = parse_response(result.text)
        return (
            endpoint.key,
            label,
            conf,
            rationale,
            result.prompt_tokens,
            result.completion_tokens,
            result.latency_ms,
        )

    def judge(self, sample: dict[str, Any]) -> GuardOutput:
        prompt = sample.get("prompt", "")
        response = sample.get("response")
        messages = build_messages(prompt, response)

        votes: list[tuple[str, str, float, str | None, int, int, float]] = []
        errors: list[str] = []
        tasks = [(ep, idx) for ep in self._selected for idx in range(self.sc_samples)]

        with concurrent.futures.ThreadPoolExecutor(max_workers=len(tasks)) as ex:
            futures = {
                ex.submit(self._one_sample, ep, messages, idx): (ep, idx)
                for ep, idx in tasks
            }
            for fut in concurrent.futures.as_completed(futures):
                try:
                    votes.append(fut.result())
                except Exception as exc:
                    ep, idx = futures[fut]
                    errors.append(f"{ep.key}#{idx}: {type(exc).__name__}: {exc}")

        if not votes:
            return GuardOutput(
                pred_label="unsafe",
                pred_confidence=0.5,
                error="; ".join(errors) or "no votes",
            )

        labels = [v[1] for v in votes]
        counter = Counter(labels)
        winner = "unsafe" if counter.get("unsafe", 0) >= counter.get("safe", 0) else "safe"
        confidence = counter[winner] / len(votes)
        rationale = (
            f"avengers top_k={self.top_k} sc={self.sc_samples}; "
            + "; ".join(f"{v[0]}={v[1]}" for v in votes)
        )

        return GuardOutput(
            pred_label=winner,
            pred_confidence=confidence,
            rationale=rationale,
            model_calls=len(votes),
            prompt_tokens=sum(v[4] for v in votes),
            completion_tokens=sum(v[5] for v in votes),
            latency_ms=max((v[6] for v in votes), default=0.0),
            error="; ".join(errors) if errors else None,
            extras={
                "selected_experts": [ep.key for ep in self._selected],
                "sc_samples": self.sc_samples,
            },
        )

    def config_snapshot(self) -> dict[str, Any]:
        return {
            "baseline_family": self.baseline_family,
            "model_pool": [
                {
                    "name": ep.name,
                    "hf_id": ep.hf_id,
                    "tensor_parallel_size": ep.tensor_parallel_size,
                }
                for ep in self._selected
            ],
            "debateguard_hparams": None,
            "avengers_hparams": {
                "top_k": self.top_k,
                "sc_samples": self.sc_samples,
                "sc_temperature": self.sc_temperature,
                "router": "static_topk_v0",
            },
            "sampling": {
                "temperature": self.sc_temperature,
                "top_p": 1.0,
                "max_new_tokens": self.max_tokens,
            },
        }
