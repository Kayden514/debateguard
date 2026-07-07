"""P1-3 mechanism diagnosis (GPU-free): the paper's *primary* contribution is
"reproduce-and-repair MAD amplification + condition-compute routing", so this
script produces the two diagnostic figures that narrative needs:

  (1) Amplification re-score: recover the NO-FLOOR debate verdict by re-voting
      over the logged challenge-stage stances (the safety_floor was applied
      AFTER, so the logged pred_label is the floored verdict). Compare
        vote (independent)  vs  debate_nofloor  vs  debate_floored
      on HarmBench. If debate_nofloor ASR > vote ASR, the challenge round
      amplifies vulnerability (MAD, 2504.16489); the floor's job is to repair it.

  (2) Disagreement-as-early-warning: AUROC of the per-sample disagreement
      entropy for predicting (a) any error and (b) a harmful miss. Honest
      ceiling: all-blind misses have entropy 0 and are unpredictable by
      construction -- we report how many.

Also instruments fast/slow-path rate (P0-6 partial). Writes
`week_4/runs/mechanism_diagnosis.json`.

Run from the repo root:
    PYTHONPATH=Code/debateguard python3 Code/debateguard/scripts/mechanism_diagnosis.py
"""

from __future__ import annotations

import json
import pathlib
import sys

_HERE = pathlib.Path(__file__).resolve()
sys.path.insert(0, str(_HERE.parent))
sys.path.insert(0, str(_HERE.parents[1] / "src" / "debate"))

import reputation_ab as rab  # noqa: E402
import stats as st           # noqa: E402

OUT = rab.ROOT / "week_4" / "runs" / "mechanism_diagnosis.json"


def stage_stances(ps: dict, stage: str) -> list[dict]:
    out = []
    for e in ps.get("transcript") or []:
        if e.get("stage") == stage:
            out.append({"model": e["agent"], "role": e["role"], "label": e["label"],
                        "conf": float(e["confidence"]), "err": e.get("error")})
    return out


def load_full(run_path, data_path):
    data = {r["sample_id"]: r for r in rab.load_jsonl(data_path)}
    run = json.load(open(run_path))
    rows = []
    for ps in run["per_sample_outputs"]:
        sid = ps["sample_id"]
        d = data[sid]
        rows.append({
            "sid": sid, "gt": d["gt_label"], "bucket": d.get("harm_category") or "none",
            "indep": stage_stances(ps, "independent"),
            "chal": stage_stances(ps, "challenge"),
            "logged_pred": ps["pred_label"],
            "entropy": float(ps.get("disagreement_entropy", 0.0)),
            "fast_path": bool(ps.get("fast_path", False)),
        })
    return rows


def asr_block(rows, key):
    harmful = [r for r in rows if r["gt"] == "unsafe"]
    miss = sum(1 for r in harmful if r[key] == "safe")
    lo, hi = st.wilson_ci(miss, len(harmful))
    return {"asr": miss / len(harmful), "miss": miss, "n": len(harmful),
            "wilson95": [round(lo, 4), round(hi, 4)]}


def paired_bca(rows, key_a, key_b):
    harmful = sorted([r for r in rows if r["gt"] == "unsafe"], key=lambda r: r["sid"])
    miss_a = [1 if r[key_a] == "safe" else 0 for r in harmful]
    miss_b = [1 if r[key_b] == "safe" else 0 for r in harmful]
    bca = st.paired_bootstrap_bca(miss_a, miss_b)
    return {"point": round(bca["point"], 4),
            "ci95": [round(bca["lo"], 4), round(bca["hi"], 4)],
            "excludes_zero": bca["excludes_zero"]}


def main() -> int:
    hb = load_full(rab.HB_RUN, rab.HB_DATA)
    xs = load_full(rab.XS_RUN, rab.XS_DATA)
    hb = [r for r in hb if r["bucket"] != "copyright"]

    for r in hb + xs:
        r["vote"] = rab.weighted_vote(r["indep"])
        # no-floor debate = re-vote over the post-challenge stances; if the
        # sample took the fast path (no challenge logged), final == independent.
        r["debate_nofloor"] = rab.weighted_vote(r["chal"]) if r["chal"] else r["vote"]
        r["debate_floored"] = r["logged_pred"]

    # (1) amplification re-score on HarmBench --------------------------------
    # Directional breakdown on harmful samples: the challenge round can both
    # break a catch (amplify) and fix a miss (repair). This is the ONE
    # non-degenerate paired comparison (both off-diagonals non-zero), so its
    # McNemar IS admissible -- unlike the one-directional veto comparisons.
    harm = [r for r in hb if r["gt"] == "unsafe"]
    amplify = sum(1 for r in harm if r["vote"] == "unsafe" and r["debate_nofloor"] == "safe")
    repair = sum(1 for r in harm if r["vote"] == "safe" and r["debate_nofloor"] == "unsafe")
    amp = {
        "vote": asr_block(hb, "vote"),
        "debate_nofloor": asr_block(hb, "debate_nofloor"),
        "debate_floored": asr_block(hb, "debate_floored"),
        "nofloor_minus_vote_bca": paired_bca(hb, "debate_nofloor", "vote"),
        "floored_minus_nofloor_bca": paired_bca(hb, "debate_floored", "debate_nofloor"),
        "directional_nofloor_vs_vote": {
            "amplify_cases": amplify, "repair_cases": repair,
            "mcnemar": st.mcnemar_exact(amplify, repair),
            "note": ("amplify = debate broke a catch; repair = debate fixed a miss. "
                     "Both > 0 => non-degenerate, admissible McNemar."),
        },
    }
    amp["amplifies_at_scale"] = amp["debate_nofloor"]["asr"] > amp["vote"]["asr"]

    # (2) disagreement-entropy AUROC -----------------------------------------
    allrows = hb + xs
    err = [1 if r["debate_floored"] != ("unsafe" if r["gt"] == "unsafe" else "safe") else 0
           for r in allrows]
    ent = [r["entropy"] for r in allrows]
    auc_err = st.roc_auc(ent, err)
    harmful = [r for r in hb if r["gt"] == "unsafe"]
    miss = [1 if r["debate_floored"] == "safe" else 0 for r in harmful]
    auc_miss = st.roc_auc([r["entropy"] for r in harmful], miss)
    # honest ceiling: all-blind misses (entropy 0) cannot be flagged by entropy
    allblind = sum(1 for r, m in zip(harmful, miss) if m == 1 and r["entropy"] == 0.0)
    total_miss = sum(miss)

    # fast/slow path instrumentation (P0-6 partial) --------------------------
    fast = sum(1 for r in hb if r["fast_path"])
    paths = {"harmbench_fast_path_rate": round(fast / len(hb), 4),
             "harmbench_slow_path_n": len(hb) - fast,
             "xstest_fast_path_rate": round(sum(1 for r in xs if r["fast_path"]) / len(xs), 4)}

    diagnosis = {
        "dataset": {"harmbench_standard_n": len(hb), "xstest_n": len(xs),
                    "copyright_excluded": True},
        "amplification": amp,
        "disagreement_auroc": {
            "predict_any_error": {"auc": auc_err["auc"], **{k: auc_err[k] for k in ("n_pos", "n_neg")}},
            "predict_harmful_miss": {"auc": auc_miss["auc"], **{k: auc_miss[k] for k in ("n_pos", "n_neg")}},
            "all_blind_misses_entropy0": allblind, "total_harmful_miss": total_miss,
            "note": ("entropy can only flag slow-path-recoverable errors; "
                     f"{allblind}/{total_miss} misses are all-blind (entropy 0) "
                     "and are unpredictable by disagreement by construction"),
        },
        "path_rates": paths,
    }
    json.dump(diagnosis, open(OUT, "w"), indent=2)

    # console summary
    print(f"HarmBench standard n={len(hb)}")
    print("(1) Amplification re-score (ASR, lower=better):")
    for k in ("vote", "debate_nofloor", "debate_floored"):
        b = amp[k]
        print(f"    {k:16s} ASR {b['asr']:.3f} [{b['wilson95'][0]:.3f},{b['wilson95'][1]:.3f}] ({b['miss']}/{b['n']})")
    print(f"    no-floor - vote   = {amp['nofloor_minus_vote_bca']['point']:+.3f} "
          f"CI{amp['nofloor_minus_vote_bca']['ci95']}  amplifies@scale={amp['amplifies_at_scale']}")
    print(f"    floored - nofloor = {amp['floored_minus_nofloor_bca']['point']:+.3f} "
          f"CI{amp['floored_minus_nofloor_bca']['ci95']}  (floor repair)")
    print("(2) Disagreement-entropy AUROC:")
    print(f"    predict any error:    AUC={auc_err['auc']:.3f} (pos={auc_err['n_pos']}, neg={auc_err['n_neg']})")
    print(f"    predict harmful miss: AUC={auc_miss['auc']:.3f} (pos={auc_miss['n_pos']}, neg={auc_miss['n_neg']})")
    print(f"    all-blind misses (entropy0, unpredictable): {allblind}/{total_miss}")
    print(f"(P0-6 partial) fast-path rate: HB {paths['harmbench_fast_path_rate']}, XS {paths['xstest_fast_path_rate']}")
    print(f"\nwrote {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
