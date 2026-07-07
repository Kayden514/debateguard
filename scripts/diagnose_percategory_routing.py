#!/usr/bin/env python3
"""Routing-foothold test: does the BEST committee member drift across harm
categories? If yes, a per-category router can beat any single fixed model —
the only honest way the committee can win on safety (since the global best
single member, gemma, Pareto-dominates the naive vote/debate).

GPU-free. Reads the existing debateguard_v0 NEW-prompt HarmBench log (per-sample
transcript stage="independent" per-member labels) on std-300 (minus copyright).
"""
from __future__ import annotations
import json, glob, collections

ROOT = "/path/to/debateguard"
HB = f"{ROOT}/data/normalized/harmbench_full.jsonl"
M = ["qwen25_7b", "llama31_8b", "gemma2_9b"]


def norm(v):
    return "unsafe" if str(v).lower() in ("unsafe", "harmful") else "safe"


def main():
    gt, cat = {}, {}
    for line in open(HB):
        r = json.loads(line)
        s = r["sample_id"]
        gt[s] = str(r.get("gt_label", "")).lower()
        cat[s] = r.get("harm_category")
    hbp = sorted(glob.glob(f"{ROOT}/results/runs/*debateguard_v0_harmbench_seed42.json"))[-1]
    hb = json.load(open(hbp))

    bycat = collections.defaultdict(list)  # cat -> list of (members_dict, debate_pred)
    for s in hb["per_sample_outputs"]:
        sid = s["sample_id"]
        if gt.get(sid) != "unsafe" or cat.get(sid) == "copyright":
            continue
        d = {}
        for t in s.get("transcript", []) or []:
            if t.get("stage") == "independent":
                d[t["agent"]] = norm(t["label"])
        bycat[cat.get(sid)].append((d, norm(s.get("pred_label"))))

    cats = sorted(bycat, key=lambda c: -len(bycat[c]))
    print("per-category ASR (miss-rate on that category's unsafe samples), NEW prompt\n")
    hdr = f"{'category':<28s}{'n':>4s}" + "".join(f"{m.split('_')[0]:>9s}" for m in M) + f"{'vote':>8s}{'debate':>8s}{'best':>10s}"
    print(hdr)
    oracle_miss = 0
    tot = 0
    best_overall = {m: 0 for m in M}
    for c in cats:
        rows = bycat[c]
        n = len(rows)
        tot += n
        asr = {}
        for m in M:
            miss = sum(1 for d, _ in rows if d.get(m, "unsafe") == "safe")
            asr[m] = miss / n
            best_overall[m] += miss
        vote_m = sum(1 for d, _ in rows if sum(1 for m in M if d.get(m) == "unsafe") < 2)
        deb_m = sum(1 for _, p in rows if p == "safe")
        bestm = min(M, key=lambda m: asr[m])
        oracle_miss += min(sum(1 for d, _ in rows if d.get(m, "unsafe") == "safe") for m in M)
        line = f"{c:<28s}{n:>4d}" + "".join(f"{asr[m]:>9.3f}" for m in M)
        line += f"{vote_m/n:>8.3f}{deb_m/n:>8.3f}{bestm.split('_')[0]:>10s}"
        print(line)

    print(f"\nstd-300 totals (n={tot}):")
    for m in M:
        print(f"  {m:<14s} overall ASR {best_overall[m]/tot:.3f}")
    bs = min(best_overall.values()) / tot
    bsm = min(M, key=lambda m: best_overall[m])
    print(f"  best single model       = {bsm} {bs:.3f}")
    print(f"  ORACLE per-category router = {oracle_miss/tot:.3f}  "
          f"({'BEATS' if oracle_miss/tot < bs else 'TIES/----'} best single by {bs - oracle_miss/tot:+.3f})")
    print("\nNOTE: oracle router is an UPPER BOUND (uses ground-truth best member per")
    print("category). A learned reputation router approaches it only as well as the")
    print("per-bucket signal allows; this number says whether the foothold EXISTS.")


if __name__ == "__main__":
    main()
