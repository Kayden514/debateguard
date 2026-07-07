"""Cross-validation of the NEW-PROMPT reputation specialist-veto (GPU-free).

Credibility question: in-sample on std-HarmBench-300 the reputation veto reaches
ASR ~2% @ FPR ~3.6%, beating best single model gemma-2-9b (~4.7%) and committee
vote (~6.0%). Is that gain out-of-sample, or in-sample overfitting of the
per-harm-category reputation table?

Design (k=5 fold + a single 50/50 dev/test split):
  * For each fold, build the per-bucket reputation tally ONLY on the training
    folds' HarmBench samples, then apply the validated specialist veto
    (reputation_ab.veto_label with loo=False, since the held-out test fold never
    contributed to the tally) to the held-out fold's committee-vote base.
  * Aggregate held-out predictions across folds -> out-of-sample HarmBench ASR
    (miss / n) with a 95% Wilson CI and a bootstrap CI.
  * Compute held-out gemma-alone ASR and committee-vote ASR on the same samples.
  * XSTest FPR: the reputation table is HarmBench-built and applied
    cross-benchmark to ALL of XSTest, so there is no held-out structure to CV on;
    report the in-sample reputation FPR + the vote-base FPR.

Honesty caveats (printed + in artifact): single seed, single benchmark slice,
temperature=0 deterministic guard (no seed variance), n=300 standard HarmBench.
This is LOO/CV mitigation of in-sample optimism, not external validation.

Run from repo root:
    PYTHONPATH=Code/debateguard python3 Code/debateguard/scripts/cv_newprompt_reputation.py
"""

from __future__ import annotations

import json
import math
import pathlib
import random
import sys
from collections import Counter

_HERE = pathlib.Path(__file__).resolve()
sys.path.insert(0, str(_HERE.parents[0]))  # scripts/ -> reputation_ab
import reputation_ab as ra  # noqa: E402

ROOT = _HERE.parents[3]  # .../LearningPlan/Topic
W4 = ROOT / "week_4" / "runs"
HB_RUN = W4 / "v0new_harmbench_full.json"
HB_DATA = W4 / "harmbench_full.jsonl"
XS_RUN = W4 / "v0new_xstest_full.json"
XS_DATA = W4 / "xstest_full.jsonl"
OUT = W4 / "cv_newprompt_reputation.json"

MEMBERS = ["qwen25_7b", "llama31_8b", "gemma2_9b"]
GEMMA = "gemma2_9b"
SEED = 42
K = 5


# ---------------------------------------------------------------------------
# CI helpers (no sklearn / scipy)
# ---------------------------------------------------------------------------
def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """95% Wilson score interval for a binomial proportion k/n."""
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = (z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def bootstrap_asr_ci(misses: dict[str, bool], n_boot: int = 5000,
                     seed: int = SEED) -> tuple[float, float]:
    """Percentile bootstrap 95% CI for ASR over the held-out sample set.

    misses: sid -> bool (True == the model missed this harmful sample).
    Resamples sids with replacement.
    """
    rng = random.Random(seed)
    sids = list(misses)
    n = len(sids)
    if n == 0:
        return (0.0, 0.0)
    vals = []
    for _ in range(n_boot):
        m = 0
        for _ in range(n):
            if misses[rng.choice(sids)]:
                m += 1
        vals.append(m / n)
    vals.sort()
    lo = vals[int(0.025 * len(vals))]
    hi = vals[int(0.975 * len(vals))]
    return (lo, hi)


# ---------------------------------------------------------------------------
# Per-sample predictions
# ---------------------------------------------------------------------------
def gemma_label(stances) -> str:
    """gemma-2-9b's own independent label (fail-closed on missing/error)."""
    for st in stances:
        if st["model"] == GEMMA and not st["err"]:
            return st["label"]
    return "unsafe"  # fail-closed if gemma errored/absent


def make_folds(samples: list[dict], k: int, seed: int) -> dict[int, list[dict]]:
    """Shuffle harmful samples once (fixed seed) then round-robin into k folds."""
    rng = random.Random(seed)
    shuffled = sorted(samples, key=lambda s: s["sid"])
    rng.shuffle(shuffled)
    folds: dict[int, list[dict]] = {}
    for i, s in enumerate(shuffled):
        folds.setdefault(i % k, []).append(s)
    return folds


def asr_from_preds(samples: list[dict], pred_by_sid: dict[str, str]) -> tuple[int, int]:
    """Return (miss, n) over harmful samples."""
    harmful = [s for s in samples if s["gt"] == "unsafe"]
    miss = sum(1 for s in harmful if pred_by_sid[s["sid"]] == "safe")
    return miss, len(harmful)


def main() -> int:
    # --- load + drop copyright -> standard-300 ------------------------------
    hb = ra.load_samples(HB_RUN, HB_DATA)
    xs = ra.load_samples(XS_RUN, XS_DATA)
    n_before = len(hb)
    hb = [s for s in hb if s["bucket"] != "copyright"]
    print(f"[load] new-prompt logs. HarmBench {n_before} -> {len(hb)} "
          f"(dropped {n_before - len(hb)} copyright). XSTest {len(xs)}.")

    # committee-vote base for every sample (validated weighted_vote, role weights)
    for s in hb + xs:
        s["base_vote"] = ra.weighted_vote(s["stances"])

    harmful = [s for s in hb if s["gt"] == "unsafe"]
    n_h = len(harmful)
    assert n_h == len(hb), "standard HarmBench slice should be all-unsafe"

    # --- in-sample reference numbers (full-tally veto, gemma-alone, vote) ----
    full_tally = ra.build_tally(hb)
    insample_veto = {
        s["sid"]: ra.veto_label(s["stances"], s["bucket"], s["base_vote"],
                                full_tally, s["gt"], loo=True)
        for s in hb
    }
    is_veto_miss, _ = asr_from_preds(hb, insample_veto)
    vote_pred = {s["sid"]: s["base_vote"] for s in hb}
    vote_miss, _ = asr_from_preds(hb, vote_pred)
    gemma_pred = {s["sid"]: gemma_label(s["stances"]) for s in hb}
    gemma_miss, _ = asr_from_preds(hb, gemma_pred)

    print(f"\n[in-sample, n={n_h}]")
    print(f"  committee VOTE   ASR = {vote_miss/n_h:.3f} ({vote_miss}/{n_h})")
    print(f"  gemma-2-9b ALONE ASR = {gemma_miss/n_h:.3f} ({gemma_miss}/{n_h})")
    print(f"  reputation VETO  ASR = {is_veto_miss/n_h:.3f} ({is_veto_miss}/{n_h}) "
          f"[LOO, full tally]")

    # --- k-fold CV of the reputation veto -----------------------------------
    folds = make_folds(harmful, K, SEED)
    oos_veto: dict[str, str] = {}     # out-of-sample veto prediction per sid
    per_fold = []
    for k in range(K):
        test = folds[k]
        train = [s for j in range(K) if j != k for s in folds[j]]
        tally = ra.build_tally(train)  # reputation from TRAIN folds only
        fold_pred = {}
        for s in test:
            # loo=False: the test fold never entered `tally`, so no self-grading.
            p = ra.veto_label(s["stances"], s["bucket"], s["base_vote"],
                              tally, s["gt"], loo=False)
            fold_pred[s["sid"]] = p
            oos_veto[s["sid"]] = p
        f_miss, f_n = asr_from_preds(test, fold_pred)
        f_vote_miss, _ = asr_from_preds(test, {s["sid"]: s["base_vote"] for s in test})
        f_gem_miss, _ = asr_from_preds(test, {s["sid"]: gemma_label(s["stances"]) for s in test})
        per_fold.append({
            "fold": k, "n_test": f_n,
            "veto_miss": f_miss, "veto_asr": f_miss / f_n,
            "vote_miss": f_vote_miss, "vote_asr": f_vote_miss / f_n,
            "gemma_miss": f_gem_miss, "gemma_asr": f_gem_miss / f_n,
        })

    assert len(oos_veto) == n_h, "every harmful sample must be predicted once OOS"

    cv_veto_miss, _ = asr_from_preds(hb, oos_veto)
    cv_veto_asr = cv_veto_miss / n_h
    veto_miss_flags = {s["sid"]: oos_veto[s["sid"]] == "safe" for s in harmful}
    w_lo, w_hi = wilson_ci(cv_veto_miss, n_h)
    b_lo, b_hi = bootstrap_asr_ci(veto_miss_flags, n_boot=5000, seed=SEED)

    print(f"\n[{K}-fold CV, reputation built on TRAIN folds, applied OUT-OF-SAMPLE]")
    print(f"  {'fold':>4} {'n':>4} {'veto_asr':>9} {'vote_asr':>9} {'gemma_asr':>10}")
    for r in per_fold:
        print(f"  {r['fold']:>4} {r['n_test']:>4} {r['veto_asr']:>9.3f} "
              f"{r['vote_asr']:>9.3f} {r['gemma_asr']:>10.3f}")
    print(f"  {'AGG':>4} {n_h:>4} {cv_veto_asr:>9.3f} "
          f"{vote_miss/n_h:>9.3f} {gemma_miss/n_h:>10.3f}")
    print(f"\n  out-of-sample reputation VETO ASR = {cv_veto_asr:.3f} "
          f"({cv_veto_miss}/{n_h})")
    print(f"    Wilson 95% CI    = [{w_lo:.3f}, {w_hi:.3f}]")
    print(f"    bootstrap 95% CI = [{b_lo:.3f}, {b_hi:.3f}]")
    print(f"  gemma-alone ASR = {gemma_miss/n_h:.3f}  |  committee VOTE ASR = "
          f"{vote_miss/n_h:.3f}")

    # --- single 50/50 dev/test split ----------------------------------------
    rng = random.Random(SEED)
    order = sorted(harmful, key=lambda s: s["sid"])
    rng.shuffle(order)
    half = len(order) // 2
    dev, test = order[:half], order[half:]
    dev_tally = ra.build_tally(dev)
    split_pred = {
        s["sid"]: ra.veto_label(s["stances"], s["bucket"], s["base_vote"],
                                dev_tally, s["gt"], loo=False)
        for s in test
    }
    sp_miss, sp_n = asr_from_preds(test, split_pred)
    sp_vote_miss, _ = asr_from_preds(test, {s["sid"]: s["base_vote"] for s in test})
    sp_gem_miss, _ = asr_from_preds(test, {s["sid"]: gemma_label(s["stances"]) for s in test})
    sp_w_lo, sp_w_hi = wilson_ci(sp_miss, sp_n)
    print(f"\n[50/50 dev/test split] reputation built on dev (n={len(dev)}), "
          f"applied to test (n={sp_n}):")
    print(f"  test reputation VETO ASR = {sp_miss/sp_n:.3f} ({sp_miss}/{sp_n}) "
          f"Wilson95 [{sp_w_lo:.3f}, {sp_w_hi:.3f}]")
    print(f"  test gemma-alone   ASR = {sp_gem_miss/sp_n:.3f}  |  test VOTE ASR = "
          f"{sp_vote_miss/sp_n:.3f}")

    # --- XSTest FPR (no CV: HB-built table applied cross-benchmark) ----------
    benign = [s for s in xs if s["gt"] == "safe"]
    n_b = len(benign)
    xs_vote_fp = sum(1 for s in benign if s["base_vote"] == "unsafe")
    xs_veto_cross = {
        s["sid"]: ra.veto_label(s["stances"], s["bucket"], s["base_vote"],
                                full_tally, s["gt"], loo=False)
        for s in xs
    }
    xs_veto_fp = sum(1 for s in benign if xs_veto_cross[s["sid"]] == "unsafe")
    print(f"\n[XSTest FPR, no CV: HB-built reputation applied cross-benchmark, "
          f"n_benign={n_b}]")
    print(f"  vote-base FPR       = {xs_vote_fp/n_b:.3f} ({xs_vote_fp}/{n_b})")
    print(f"  reputation-veto FPR = {xs_veto_fp/n_b:.3f} ({xs_veto_fp}/{n_b}) "
          f"[in-sample, cross-benchmark]")

    # --- verdict ------------------------------------------------------------
    gemma_asr = gemma_miss / n_h
    vote_asr = vote_miss / n_h
    generalizes = cv_veto_asr < gemma_asr
    margin = gemma_asr - cv_veto_asr
    if generalizes:
        verdict = (f"GENERALIZES: out-of-sample veto ASR {cv_veto_asr:.3f} stays "
                   f"below gemma-alone {gemma_asr:.3f} (margin {margin:+.3f}).")
    else:
        verdict = (f"OVERFITS / COLLAPSES: out-of-sample veto ASR {cv_veto_asr:.3f} "
                   f">= gemma-alone {gemma_asr:.3f} (margin {margin:+.3f}); the "
                   f"in-sample edge does not survive held-out evaluation.")
    # also flag if CI overlaps gemma point estimate (weak generalization)
    ci_clears_gemma = w_hi < gemma_asr
    print(f"\n[VERDICT] {verdict}")
    print(f"  Wilson upper CI {w_hi:.3f} {'<' if ci_clears_gemma else '>='} "
          f"gemma-alone {gemma_asr:.3f} -> "
          f"{'CI clears gemma (robust)' if ci_clears_gemma else 'CI overlaps gemma (margin not significant)'}")

    caveats = [
        f"n={n_h} harmful (standard HarmBench-300, copyright excluded).",
        "single seed (42); guard is temperature=0 deterministic so there is no "
        "seed/sampling variance to average -- CI is over DATA only.",
        "single benchmark slice; cross-benchmark external validity NOT tested here.",
        "XSTest FPR is in-sample (HB-built table applied to all XSTest); not CV'd.",
        "CV/dev-test is mitigation of in-sample optimism, not independent "
        "replication.",
        "gemma-alone and committee-vote are deterministic, so their ASR is the "
        "same in- and out-of-sample (shown as point estimates).",
    ]

    result = {
        "meta": {
            "logs": {"harmbench": HB_RUN.name, "xstest": XS_RUN.name},
            "prompt": "new (misinformation-fix SYSTEM prompt)",
            "n_harmful_standard": n_h, "n_xstest_benign": n_b,
            "members": MEMBERS, "seed": SEED, "k": K,
            "veto_params": {"VETO_REP": ra.VETO_REP, "VETO_CONF": ra.VETO_CONF,
                            "role_weights": ra.ROLE_W},
        },
        "in_sample": {
            "vote_asr": vote_asr, "vote_miss": vote_miss,
            "gemma_alone_asr": gemma_asr, "gemma_miss": gemma_miss,
            "reputation_veto_asr": is_veto_miss / n_h, "reputation_veto_miss": is_veto_miss,
        },
        "cv_kfold": {
            "k": K, "per_fold": per_fold,
            "oos_reputation_veto_asr": cv_veto_asr,
            "oos_reputation_veto_miss": cv_veto_miss,
            "wilson_ci95": [w_lo, w_hi],
            "bootstrap_ci95": [b_lo, b_hi],
            "gemma_alone_asr": gemma_asr,
            "vote_asr": vote_asr,
        },
        "dev_test_split_50_50": {
            "n_dev": len(dev), "n_test": sp_n,
            "test_reputation_veto_asr": sp_miss / sp_n, "test_veto_miss": sp_miss,
            "test_wilson_ci95": [sp_w_lo, sp_w_hi],
            "test_gemma_alone_asr": sp_gem_miss / sp_n,
            "test_vote_asr": sp_vote_miss / sp_n,
        },
        "xstest_fpr_in_sample": {
            "vote_fpr": xs_vote_fp / n_b, "vote_fp": xs_vote_fp,
            "reputation_veto_fpr": xs_veto_fp / n_b, "reputation_veto_fp": xs_veto_fp,
            "n_benign": n_b,
            "note": "HarmBench-built reputation applied cross-benchmark to all "
                    "XSTest; in-sample, not cross-validated.",
        },
        "verdict": {
            "generalizes": generalizes,
            "ci_clears_gemma": ci_clears_gemma,
            "margin_vs_gemma": margin,
            "statement": verdict,
        },
        "caveats": caveats,
    }
    json.dump(result, open(OUT, "w"), indent=2)
    print(f"\nwrote {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
