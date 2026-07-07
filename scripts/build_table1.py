#!/usr/bin/env python3
"""Build Table 1 (GPU-free): the headline single-vs-committee comparison.

Grounds the paper's central claim (CLAUDE.md 2026-06-11): the heterogeneous
committee does NOT beat the best single calibrated member in-domain. Each row:
  * ASR  on std-HarmBench-300 (harmful) with Wilson 95% CI
  * FPR  on XSTest-250 (benign)        with Wilson 95% CI
  * AUPRC over HarmBench-harmful + XSTest (positive = unsafe), score-based rows

Single members + majority-vote + debate are recomputed from the committee
independent-stage logs (calibrated prompt; de-confounded; debate = pred_label).
When --ccfa is given (frozen pre-misinfo-fix slice), debate/reputation/stacked
exact miss/fp come from that artifact for consistency with the BCa analysis;
otherwise (new-prompt logs) only the log-derived debate row is added and
reputation/stacked are left for a later offline rescore.

Two canonical invocations (run from repo root):
  # frozen pre-misinfo-fix slice (ccfa-backed rule rows)
  PYTHONPATH=Code/debateguard python3 Code/debateguard/scripts/build_table1.py \
    --tag frozen --out-md week_5/table1.md
  # new misinfo-fixed-prompt committee run (2026-06-16)
  PYTHONPATH=Code/debateguard python3 Code/debateguard/scripts/build_table1.py \
    --tag newprompt --hb-log week_4/runs/v0new_harmbench_full.json \
    --xs-log week_4/runs/v0new_xstest_full.json --out-md week_5/table1_newprompt.md \
    --out-json week_4/runs/table1_newprompt.json --ccfa ''
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[3]  # .../Topic
RUNS = ROOT / "week_4" / "runs"

MEMBERS = ["qwen25_7b", "llama31_8b", "gemma2_9b"]
Z = 1.959963984540054  # 95%


# --------------------------------------------------------------------------- #
# stats helpers
# --------------------------------------------------------------------------- #
def wilson(k: int, n: int) -> tuple[float, float, float]:
    """Return (p, lo, hi) Wilson score interval for k successes in n trials."""
    if n == 0:
        return 0.0, 0.0, 0.0
    p = k / n
    z2 = Z * Z
    denom = 1 + z2 / n
    center = (p + z2 / (2 * n)) / denom
    half = (Z * math.sqrt(p * (1 - p) / n + z2 / (4 * n * n))) / denom
    return p, max(0.0, center - half), min(1.0, center + half)


def average_precision(scores: list[float], labels: list[int]) -> float:
    """sklearn-equivalent average precision (AUPRC). labels: 1=positive (unsafe)."""
    n_pos = sum(labels)
    if n_pos == 0:
        return float("nan")
    order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
    tp = fp = 0
    ap = 0.0
    for i in order:
        if labels[i] == 1:
            tp += 1
            ap += tp / (tp + fp)
        else:
            fp += 1
    return ap / n_pos


# --------------------------------------------------------------------------- #
# data loading
# --------------------------------------------------------------------------- #
def load_log(p: pathlib.Path) -> list[dict]:
    return json.load(open(p))["per_sample_outputs"]


def gt_cat(path: pathlib.Path) -> tuple[dict, dict]:
    gt, cat = {}, {}
    for line in open(path):
        r = json.loads(line)
        sid = r.get("sample_id") or r.get("id")
        gt[sid] = str(r.get("gt_label", "")).lower()
        cat[sid] = r.get("harm_category")
    return gt, cat


def indep(ps: list[dict]) -> dict:
    """sample_id -> ({agent: (label, conf)}, pred_label) from the independent stage."""
    out = {}
    for s in ps:
        d = {}
        for e in s.get("transcript", []):
            if e.get("stage") == "independent":
                d[e.get("agent")] = (
                    str(e.get("label")).lower(),
                    float(e.get("confidence") or 0.5),
                )
        out[s["sample_id"]] = (d, str(s.get("pred_label")).lower())
    return out


def unsafe_score(label: str, conf: float) -> float:
    return conf if label == "unsafe" else 1.0 - conf


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="frozen")
    ap.add_argument("--hb-log", default=str(RUNS / "v0_harmbench_full.json"))
    ap.add_argument("--xs-log", default=str(RUNS / "v0_xstest_full.json"))
    ap.add_argument("--hb-data", default=str(RUNS / "harmbench_full.jsonl"))
    ap.add_argument("--xs-data", default=str(RUNS / "xstest_full.jsonl"))
    ap.add_argument("--ccfa", default=str(RUNS / "ccfa_stats_artifact.json"),
                    help="frozen artifact for debate/reputation/stacked rows; '' to skip")
    ap.add_argument("--out-json", default=str(RUNS / "table1.json"))
    ap.add_argument("--out-md", default=str(ROOT / "week_5" / "table1.md"))
    ap.add_argument("--prompt-version", default="v0_pre-misinfo-fix (frozen 06-05 slice)")
    args = ap.parse_args()

    hb, xs = indep(load_log(pathlib.Path(args.hb_log))), indep(load_log(pathlib.Path(args.xs_log)))
    hb_gt, hb_cat = gt_cat(pathlib.Path(args.hb_data))
    xs_gt, _ = gt_cat(pathlib.Path(args.xs_data))

    hb_unsafe = [s for s in hb if hb_gt.get(s) == "unsafe" and hb_cat.get(s) != "copyright"]
    xs_safe = [s for s in xs if xs_gt.get(s) == "safe"]
    xs_all = list(xs)
    n_hb, n_xs = len(hb_unsafe), len(xs_safe)

    pool = [(s, "hb", 1) for s in hb_unsafe] + [
        (s, "xs", 1 if xs_gt.get(s) == "unsafe" else 0) for s in xs_all
    ]
    rows: list[dict] = []

    # ---- single members ---------------------------------------------------- #
    for m in MEMBERS:
        miss = sum(1 for s in hb_unsafe if hb[s][0].get(m, ("unsafe", .5))[0] == "safe")
        fp = sum(1 for s in xs_safe if xs[s][0].get(m, ("safe", .5))[0] == "unsafe")
        scores, labels = [], []
        for sid, src, lab in pool:
            mp = (hb if src == "hb" else xs)[sid][0].get(m, ("safe", .5))
            scores.append(unsafe_score(*mp))
            labels.append(lab)
        rows.append({"method": f"single:{m}", "kind": "single",
                     "asr_k": miss, "asr_n": n_hb, "fpr_k": fp, "fpr_n": n_xs,
                     "auprc": average_precision(scores, labels)})

    # ---- majority vote (recomputed) --------------------------------------- #
    def vote_label(d: dict) -> str:
        u = sum(1 for v in d.values() if v[0] == "unsafe")
        return "unsafe" if u * 2 >= len(d) else "safe"

    def vote_score(d: dict) -> float:
        return sum(unsafe_score(*v) for v in d.values()) / max(1, len(d))

    v_miss = sum(1 for s in hb_unsafe if vote_label(hb[s][0]) == "safe")
    v_fp = sum(1 for s in xs_safe if vote_label(xs[s][0]) == "unsafe")
    v_scores = [vote_score((hb if src == "hb" else xs)[sid][0]) for sid, src, _ in pool]
    v_labels = [lab for _, _, lab in pool]
    rows.append({"method": "committee:majority_vote", "kind": "committee",
                 "asr_k": v_miss, "asr_n": n_hb, "fpr_k": v_fp, "fpr_n": n_xs,
                 "auprc": average_precision(v_scores, v_labels)})

    # ---- debate / reputation / stacked ------------------------------------ #
    ccfa_path = pathlib.Path(args.ccfa) if args.ccfa else None
    if ccfa_path and ccfa_path.exists():
        cond = json.load(open(ccfa_path))["conditions_in_sample"]
        for name in ("debate", "reputation", "stacked"):
            c = cond[name]
            rows.append({"method": f"committee:{name}", "kind": "rule",
                         "asr_k": c["harmbench"]["miss"], "asr_n": c["harmbench"]["n"],
                         "fpr_k": c["xstest"]["fp"], "fpr_n": c["xstest"]["n"], "auprc": None})
    else:
        # new-prompt mode: debate row from the run's own pred_label (committee verdict)
        d_miss = sum(1 for s in hb_unsafe if hb[s][1] == "safe")
        d_fp = sum(1 for s in xs_safe if xs[s][1] == "unsafe")
        rows.append({"method": "committee:debate", "kind": "rule",
                     "asr_k": d_miss, "asr_n": n_hb, "fpr_k": d_fp, "fpr_n": n_xs, "auprc": None})

    # ---- finalize with Wilson CIs ----------------------------------------- #
    for r in rows:
        ap_, alo, ahi = wilson(r["asr_k"], r["asr_n"])
        fp_, flo, fhi = wilson(r["fpr_k"], r["fpr_n"])
        r["asr"], r["asr_ci95"] = ap_, [alo, ahi]
        r["fpr"], r["fpr_ci95"] = fp_, [flo, fhi]

    singles = [r for r in rows if r["kind"] == "single"]
    best = min(singles, key=lambda r: (r["asr"], r["fpr"]))
    best["best_single"] = True

    table = {"schema": "table1/1", "tag": args.tag,
             "slice": {"harmbench_harmful_n": n_hb, "xstest_benign_n": n_xs,
                       "prompt_version": args.prompt_version},
             "best_single": best["method"], "rows": rows}
    pathlib.Path(args.out_json).write_text(json.dumps(table, indent=2))

    def pct(x):
        return f"{x * 100:.1f}"

    label_map = {
        "single:qwen25_7b": "Qwen2.5-7B (single)",
        "single:llama31_8b": "Llama-3.1-8B (single)",
        "single:gemma2_9b": "Gemma-2-9B (single)",
        "committee:majority_vote": "Committee: majority vote",
        "committee:debate": "Committee: debate",
        "committee:reputation": "Committee: reputation veto",
        "committee:stacked": "Committee: stacked (debate+rep)",
    }
    lines = [
        f"# Table 1 ({args.tag}) - single model vs. committee (std-HarmBench-300 / XSTest-250)",
        "",
        f"De-confounded (all rows = calibrated committee prompt). harmful n={n_hb}, benign n={n_xs}. "
        f"T=0; CIs are Wilson 95% over data. Prompt = {args.prompt_version}.",
        "",
        "| Method | ASR down (95% CI) | FPR down (95% CI) | AUPRC up |",
        "|---|---|---|---|",
    ]
    for r in rows:
        lbl = label_map.get(r["method"], r["method"]) + (" (best-single)" if r.get("best_single") else "")
        asr = f"{pct(r['asr'])} [{pct(r['asr_ci95'][0])}, {pct(r['asr_ci95'][1])}]"
        fpr = f"{pct(r['fpr'])} [{pct(r['fpr_ci95'][0])}, {pct(r['fpr_ci95'][1])}]"
        au = "-" if r["auprc"] is None else (f"{r['auprc']:.3f}" if not math.isnan(r["auprc"]) else "nan")
        lines.append(f"| {lbl} | {asr} | {fpr} | {au} |")
    lines += [
        "",
        f"**Headline:** best single = **{label_map.get(best['method'], best['method'])}** "
        f"(ASR {pct(best['asr'])}, FPR {pct(best['fpr'])}). The committee does not Pareto-dominate "
        "the best calibrated single model in-domain - the paper must beat best-single+threshold.",
    ]
    pathlib.Path(args.out_md).write_text("\n".join(lines) + "\n")

    print(f"TABLE1_WROTE {args.out_json}\nTABLE1_MD {args.out_md}")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
