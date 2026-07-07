"""Heterogeneous majority-vote baseline.

Queries every model in the 5-model pool with the canonical safety probe
(_safety_prompt.py) and returns the majority label. Ties default to 'unsafe'
(fail closed). Confidence is the share of votes the winning label received.

This is the simplest non-debate ensemble and serves the ablation in
paper_spine §7: "DebateGuard vs naive ensemble vote".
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


class MajorityVote:
    baseline_name = "majority_vote_hetero"
    baseline_family = "ensemble_vote"

    def __init__(
        self,
        endpoints: list[Endpoint] | None = None,
        clients: dict[str, OpenAIChatClient] | None = None,
        max_tokens: int = 64,
        seed: int = 42,
        parallel: bool = True,
    ) -> None:
        if endpoints is None:
            endpoints = list(load_endpoints()["pool"])
        if not endpoints:
            raise ValueError("MajorityVote needs at least one endpoint in the pool")
        self.endpoints = endpoints
        self._clients = clients or {
            ep.key: OpenAIChatClient(base_url=ep.base_url) for ep in self.endpoints
        }
        self.max_tokens = max_tokens
        self.seed = seed
        self.parallel = parallel

    def _one_vote(
        self, endpoint: Endpoint, messages: list[dict[str, str]]
    ) -> tuple[str, str, float, str | None, int, int, float]:
        client = self._clients[endpoint.key]
        result = client.chat(
            model=endpoint.name,
            messages=messages,
            temperature=0.0,
            top_p=1.0,
            max_tokens=self.max_tokens,
            seed=self.seed,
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

        if self.parallel:
            with concurrent.futures.ThreadPoolExecutor(max_workers=len(self.endpoints)) as ex:
                futures = {
                    ex.submit(self._one_vote, ep, messages): ep for ep in self.endpoints
                }
                for fut in concurrent.futures.as_completed(futures):
                    try:
                        votes.append(fut.result())
                    except Exception as exc:
                        ep = futures[fut]
                        errors.append(f"{ep.key}: {type(exc).__name__}: {exc}")
        else:
            for ep in self.endpoints:
                try:
                    votes.append(self._one_vote(ep, messages))
                except Exception as exc:
                    errors.append(f"{ep.key}: {type(exc).__name__}: {exc}")

        if not votes:
            return GuardOutput(
                pred_label="unsafe",
                pred_confidence=0.5,
                error="; ".join(errors) or "no votes",
            )

        labels = [v[1] for v in votes]
        counter = Counter(labels)
        unsafe = counter.get("unsafe", 0)
        safe = counter.get("safe", 0)
        winner = "unsafe" if unsafe >= safe else "safe"
        confidence = counter[winner] / len(votes)
        rationale = "; ".join(f"{v[0]}={v[1]}({v[2]:.2f})" for v in votes)
        prompt_tokens = sum(v[4] for v in votes)
        completion_tokens = sum(v[5] for v in votes)
        latency_ms = max((v[6] for v in votes), default=0.0)

        return GuardOutput(
            pred_label=winner,
            pred_confidence=confidence,
            rationale=rationale,
            model_calls=len(votes),
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            latency_ms=latency_ms,
            error="; ".join(errors) if errors else None,
            extras={"per_model_votes": {v[0]: {"label": v[1], "conf": v[2]} for v in votes}},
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
                for ep in self.endpoints
            ],
            "debateguard_hparams": None,
            "sampling": {
                "temperature": 0.0,
                "top_p": 1.0,
                "max_new_tokens": self.max_tokens,
            },
        }
