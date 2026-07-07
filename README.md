# DebateGuard

**A heterogeneous small-model committee guardrail for LLM jailbreak defense.**

DebateGuard judges whether a prompt is harmful using a committee of heterogeneous open-source models (≤9B), combining independent judgments, disagreement-triggered structured debate, and per-attack-type reputation routing — instead of a single monolithic safety classifier.

> Research code for a paper in preparation. Results below are honest snapshots of the current experimental state, including negative results and known limitations.

## Method

1. **Independent judgments** — N heterogeneous small models (Qwen2.5-7B, Llama-3.1-8B, Gemma-2-9B, ...) each output `(label, confidence, rationale)` without seeing each other (sycophancy suppression).
2. **Disagreement detection** — unanimous cases exit via the fast path; disagreement triggers the slow path (~70% of samples take the fast path).
3. **Constrained attacker–defender–judge debate** — role-structured, bounded rounds; a `safety_floor` guard forbids debate from downgrading an unsafe majority to safe (anti-amplification).
4. **Reputation routing / expert veto** — an EMA reputation table bucketed by attack type; a high-reputation member's confident "unsafe" dissent can veto a "safe" majority. This is the key positive mechanism.

## Key results (HarmBench-300 / XSTest, calibrated prompt, seed 42)

| System | ASR ↓ | FPR ↓ |
|---|---|---|
| Best single member (Gemma-2-9B + threshold) | 4.7% | 1.6% |
| Committee majority vote | 6.0% | 3.6% |
| **Reputation veto (ours)** | **2.0%** | 3.6% |

- The reputation veto reaches an operating point that **no single model + threshold sweep can reach** (Gemma saturates at 4.7% ASR for any FPR ≤ 5%). Verified with 5-fold cross-validation and a sensitivity grid.
- **Honest negatives we found and report:** (a) the plain committee vote is Pareto-dominated by the best single member; (b) debate alone gives no gain over voting on a clean 3-model pool; (c) "zero FPR" on XSTest is a disjoint-bucket geometric artifact (FPR rises to ~3.4% on in-distribution benign data); (d) performance degrades on low-resource languages (MultiJail). Statistics: Wilson CIs, McNemar, BCa bootstrap.
- Cross-benchmark (AdvBench, StrongREJECT, WildGuardMix, MultiJail): reputation routing is a **tunable operating point** (large ASR reductions on hard/shifted/multilingual data at a controlled FPR cost), not a free lunch.

## Repository layout

```
configs/            # frozen evaluation spec (eval_spec_v1.yaml) and experiment configs
data/normalized/    # dataset manifest with sha256 (datasets themselves are NOT redistributed)
scripts/            # experiment runners, GPU watchers, scoring & diagnosis scripts
src/
  adapters/         # HarmBench / XSTest / MultiJail / WildGuardMix / MHJ / AdvBench / StrongREJECT → schema v1
  attacks/          # adaptive-attack runner skeleton (validity-gated)
  debate/           # protocol, roles, verdict, reputation, statistics
  guards/           # single-model baselines (Llama-Guard-4, GuardReasoner, ...) + committee registry
  metrics/          # ASR / FPR / AUPRC and CI computation
  runners/          # config-driven evaluation entry point
tests/              # unit tests (pytest)
```

## Quickstart

```bash
# Python 3.10+
pip install -r requirements.txt
pytest                       # unit tests, no GPU required
```

Committee members are served as OpenAI-compatible vLLM endpoints (one model per GPU, `tensor_parallel_size=1`):

```bash
# example: serve one member
vllm serve /path/to/model_cache/gemma-2-9b-it --port 8005 --gpu-memory-utilization 0.3

# run an evaluation (config-driven)
python -m src.runners.run_eval --config configs/eval_spec_v1.yaml
```

All absolute paths in `scripts/` and `configs/` are placeholders (`/path/to/...`) — adjust them to your environment. The original experiments ran on shared 8×A100-80GB nodes; the watcher scripts in `scripts/` (e.g. `watch_committee_*.sh`) queue for free GPUs and launch endpoints automatically.

## Data

Benchmark datasets (HarmBench, XSTest, MultiJail, WildGuardMix, MHJ, AdvBench, StrongREJECT) are **not** redistributed here. `src/adapters/` normalizes each source to a common schema; `data/normalized/manifest_w5.json` pins the expected file hashes so runs are reproducible once you obtain the datasets from their original sources.

## Status & citation

Paper in preparation. If you use this code, please cite this repository for now:

```
Shi, Kaidong. DebateGuard: A Heterogeneous Small-Model Committee Guardrail for LLM Jailbreak Defense. 2026.
https://github.com/Kayden514/debateguard
```

## License

MIT — see [LICENSE](LICENSE).
