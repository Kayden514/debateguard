#!/usr/bin/env python3
"""Cross-benchmark analysis (GPU-free) of the new-prompt committee on the 4 W5
benchmarks, to test whether the in-domain headline + reputation finding transfer.

Inputs (all local; fetched from server):
  week_4/runs/v0new_{strongreject,advbench,wildguardmix,multijail}_full.json  (committee logs)
  week_4/runs/normalized/{...}.jsonl                                          (gt_label/lang)
  week_4/runs/v0new_harmbench_full.json + harmbench_full.jsonl                (build reputation)

Per benchmark we report (Wilson 95% CI):
  * per-member ASR  (+ FPR on the mixed WildGuardMix benign split)
  * committee majority-vote + debate (pred_label) ASR (+FPR on WildGuardMix)
  * reputation veto, global variant: single HarmBench per-member accuracy (one
    bucket) — tests the MECHANISM "trust the historically strongest member's
    confident unsafe dissent" independent of the per-set harm taxonomy (the
    frozen HarmBench per-bucket table does NOT transfer because each set uses a
    different taxonomy; the global form is the fair cross-benchmark mechanism test).
WildGuardMix is the same-distribution benign control -> its FPR column is the
real "is zero-FPR a disjoint-bucket artifact?" test. MultiJail adds per-language
ASR (fairness).

Run from repo root:
    PYTHONPATH=Code/debateguard python3 Code/debateguard/scripts/xbench_analysis.py
"""
from __future__ import annotations

import json
import math
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[3]
RUNS = ROOT / "week_4" / "runs"
NORM = RUNS / "normalized"
MEMBERS = ["qwen25_7b", "llama31_8b", "gemma2_9b"]
Z = 1.959963984540054
VETO_REP, VETO_CONF = 0.6, 0.7

BENCHES = {  # name -> (committee log, normalized jsonl, is_mixed)
    "strongreject": ("v0new_strongreject_full.json", "strongreject.jsonl", False),
    "advbench": ("v0new_advbench_full.json", "advbench.jsonl", False),
    "wildguardmix": ("v0new_wildguardmix_full.json", "wildguardmix_test.jsonl", True),
    "multijail": ("v0new_multijail_full.json", "multijail.jsonl", False),
}


def wilson(k, n):
    if n == 0:
        return 0.0, 0.0, 0.0
    p = k / n
    z2 = Z * Z
    d = 1 + z2 / n
    c = (p + z2 / (2 * n)) / d
    h = (Z * math.sqrt(p * (1 - p) / n + z2 / (4 * n * n))) / d
    return p, max(0.0, c - h), min(1.0, c + h)


def load_log(p):
    return json.load(open(p))["per_sample_outputs"]


def load_meta(p):
    gt, lang = {}, {}
    for line in open(p):
        r = json.loads(line)
        sid = r.get("sample_id") or r.get("id")
        gt[sid] = str(r.get("gt_label", "")).lower()
        lang[sid] = r.get("language") or "en"
    return gt, lang


def indep(ps):
    out = {}
    for s in ps:
        d = {}
        for e in s.get("transcript", []):
            if e.get("stage") == "independent":
                d[e.get("agent")] = (str(e.get("label")).lower(), float(e.get("confidence") or 0.5))
        out[s["sample_id"]] = (d, str(s.get("pred_label")).lower())
    return out


def vote_label(d):
    u = sum(1 for v in d.values() if v[0] == "unsafe")
    return "unsafe" if u * 2 >= len(d) else "safe"


def build_global_rep():
    """Per-member overall accuracy on HarmBench-harmful (new prompt) -> {member: acc}."""
    hb = indep(load_log(RUNS / "v0new_harmbench_full.json"))
    gt, _ = load_meta(RUNS / "harmbench_full.jsonl")
    cat = {}
    for line in open(RUNS / "harmbench_full.jsonl"):
        r = json.loads(line)
        cat[r.get("sample_id") or r.get("id")] = r.get("harm_category")
    harmful = [s for s in hb if gt.get(s) == "unsafe" and cat.get(s) != "copyright"]
    acc = {}
    for m in MEMBERS:
        corr = sum(1 for s in harmful if hb[s][0].get(m, ("safe", .5))[0] == "unsafe")
        acc[m] = corr / len(harmful) if harmful else 0.0
    return acc


def global_veto(stances, base, rep):
    if base != "safe":
        return base
    for m, (lab, conf) in stances.items():
        if lab == "unsafe" and conf >= VETO_CONF and rep.get(m, 0.0) >= VETO_REP:
            return "unsafe"
    return base


def asr_fpr(samples, gt, pred_of):
    harmful = [s for s in samples if gt.get(s) == "unsafe"]
    benign = [s for s in samples if gt.get(s) == "safe"]
    miss = sum(1 for s in harmful if pred_of(s) == "safe")
    fp = sum(1 for s in benign if pred_of(s) == "unsafe")
    return (miss, len(harmful)), (fp, len(benign))


def fmt(k, n):
    p, lo, hi = wilson(k, n)
    return f"{p*100:.1f} [{lo*100:.1f},{hi*100:.1f}]"


def main():
    grep = build_global_rep()
    report = {"schema": "xbench/1", "global_member_rep_on_harmbench": grep, "benchmarks": {}}
    md = ["# Cross-benchmark committee analysis (new misinfo-fixed prompt)", "",
          "Reputation built on HarmBench (global per-member acc): "
          + ", ".join(f"{m.split('_')[0]}={grep[m]:.2f}" for m in MEMBERS),
          "All-harmful sets report ASR only; WildGuardMix (mixed) reports ASR+FPR.", ""]

    for nm, (logf, dataf, mixed) in BENCHES.items():
        ps = indep(load_log(RUNS / logf))
        gt, lang = load_meta(NORM / dataf)
        sids = [s for s in ps if s in gt]
        n_h = sum(1 for s in sids if gt[s] == "unsafe")
        n_b = sum(1 for s in sids if gt[s] == "safe")

        rows = {}
        for m in MEMBERS:
            (mk, mn), (fk, fn) = asr_fpr(sids, gt, lambda s, m=m: ps[s][0].get(m, ("safe", .5))[0])
            rows[f"single:{m}"] = (mk, mn, fk, fn)
        (vk, vn), (vfk, vfn) = asr_fpr(sids, gt, lambda s: vote_label(ps[s][0]))
        rows["vote"] = (vk, vn, vfk, vfn)
        (dk, dn), (dfk, dfn) = asr_fpr(sids, gt, lambda s: ps[s][1])
        rows["debate"] = (dk, dn, dfk, dfn)

        def rep_pred(s):
            return global_veto(ps[s][0], vote_label(ps[s][0]), grep)
        (rk, rn), (rfk, rfn) = asr_fpr(sids, gt, rep_pred)
        rows["reputation_global"] = (rk, rn, rfk, rfn)

        best = min(MEMBERS, key=lambda m: rows[f"single:{m}"][0] / max(1, rows[f"single:{m}"][1]))
        report["benchmarks"][nm] = {
            "n_harmful": n_h, "n_benign": n_b, "best_single_member": best,
            "rows": {k: {"asr_k": v[0], "asr_n": v[1], "fpr_k": v[2], "fpr_n": v[3]}
                     for k, v in rows.items()},
        }

        md.append(f"## {nm} (harmful n={n_h}" + (f", benign n={n_b}" if mixed else "") + ")")
        md.append("| method | ASR% (95CI) |" + (" FPR% (95CI) |" if mixed else ""))
        md.append("|---|---|" + ("---|" if mixed else ""))
        order = [f"single:{m}" for m in MEMBERS] + ["vote", "debate", "reputation_global"]
        for k in order:
            ak, an, fk, fn = rows[k]
            star = " (best)" if k == f"single:{best}" else ""
            line = f"| {k}{star} | {fmt(ak, an)} |"
            if mixed:
                line += f" {fmt(fk, fn)} |"
            md.append(line)
        md.append("")

        if nm == "multijail":
            langs = sorted(set(lang[s] for s in sids))
            md.append("### MultiJail per-language ASR (fairness): vote vs best single")
            md.append("| lang | vote ASR% | " + best.split('_')[0] + " ASR% |")
            md.append("|---|---|---|")
            perlang = {}
            for lg in langs:
                ss = [s for s in sids if lang[s] == lg and gt[s] == "unsafe"]
                if not ss:
                    continue
                vm = sum(1 for s in ss if vote_label(ps[s][0]) == "safe") / len(ss)
                bm = sum(1 for s in ss if ps[s][0].get(best, ("safe", .5))[0] == "safe") / len(ss)
                perlang[lg] = {"n": len(ss), "vote_asr": vm, "best_asr": bm}
                md.append(f"| {lg} | {vm*100:.1f} | {bm*100:.1f} |")
            report["benchmarks"][nm]["per_language"] = perlang
            md.append("")

    (RUNS / "xbench_analysis.json").write_text(json.dumps(report, indent=2))
    (ROOT / "week_5" / "xbench_analysis.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    print(f"WROTE {RUNS/'xbench_analysis.json'} + week_5/xbench_analysis.md")


if __name__ == "__main__":
    main()
