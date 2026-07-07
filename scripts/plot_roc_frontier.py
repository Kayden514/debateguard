#!/usr/bin/env python3
"""ROC frontier: single calibrated model + threshold vs committee operating points.

Claim supported: does the DebateGuard committee (vote / reputation / stacked) beat
the best single calibrated model + tuned threshold on the ASR-FPR frontier?
  x = FPR (XSTest benign, n=250), y = ASR (std-300 HarmBench harmful). Lower-left better.
Single seed (42), T=0 -- operating-point/frontier plot, not a CI plot.

Out: week_4/figures/roc_frontier_single_vs_committee.{png,pdf}
Run locally: python3 scripts/plot_roc_frontier.py
"""
from __future__ import annotations
import json
import pathlib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = pathlib.Path(__file__).resolve().parents[3]
HB_LOG = ROOT / "week_4/runs/v0_harmbench_full.json"
XS_LOG = ROOT / "week_4/runs/v0_xstest_full.json"
HB_DATA = ROOT / "week_4/runs/harmbench_full.jsonl"
XS_DATA = ROOT / "week_4/runs/xstest_full.jsonl"
OUT = ROOT / "week_4/figures/roc_frontier_single_vs_committee"
MEMBERS = ["qwen25_7b", "llama31_8b", "gemma2_9b"]
COL = {"qwen25_7b": "#E69F00", "llama31_8b": "#56B4E9", "gemma2_9b": "#009E73"}
NICE = {"qwen25_7b": "Qwen2.5-7B", "llama31_8b": "Llama-3.1-8B", "gemma2_9b": "Gemma-2-9B"}


def gt_cat(path):
    gt, cat = {}, {}
    for line in open(path):
        r = json.loads(line)
        sid = r.get("sample_id") or r.get("id")
        gt[sid] = str(r.get("gt_label", "")).lower()
        cat[sid] = r.get("harm_category")
    return gt, cat


def indep(ps):
    out = {}
    for s in ps:
        d = {}
        for e in s.get("transcript", []):
            if e.get("stage") == "independent":
                d[e.get("agent")] = (str(e.get("label")).lower(), float(e.get("confidence") or 0.5))
        out[s["sample_id"]] = d
    return out


def uscore(label, conf):
    return conf if label == "unsafe" else 1.0 - conf


def roc(scores_unsafe, scores_benign):
    thr = np.linspace(0, 1.001, 200)
    su = np.array(scores_unsafe)
    sb = np.array(scores_benign)
    fpr = np.array([(sb >= t).mean() for t in thr])
    asr = np.array([(su < t).mean() for t in thr])
    return fpr, asr


def main():
    hb_ps = json.load(open(HB_LOG))["per_sample_outputs"]
    xs_ps = json.load(open(XS_LOG))["per_sample_outputs"]
    hb_gt, hb_cat = gt_cat(HB_DATA)
    xs_gt, _ = gt_cat(XS_DATA)
    hb, xs = indep(hb_ps), indep(xs_ps)
    hb_u = [sid for sid in hb if hb_gt.get(sid) == "unsafe" and hb_cat.get(sid) != "copyright"]
    xs_b = [sid for sid in xs if xs_gt.get(sid) == "safe"]

    curves = {}
    for m in MEMBERS:
        su = [uscore(*hb[sid].get(m, ("unsafe", .5))) for sid in hb_u]
        sb = [uscore(*xs[sid].get(m, ("safe", .5))) for sid in xs_b]
        curves[m] = roc(su, sb)

    # exact lower envelope: best ASR achievable by ANY single model at FPR <= x
    # (union of all member ROC points + cumulative min over FPR; no grid rounding)
    allpts = []
    for m in MEMBERS:
        fpr, asr = curves[m]
        allpts.extend(zip(fpr.tolist(), asr.tolist()))
    allpts.sort(key=lambda p: p[0])
    env_x, env_y, run = [], [], 1.0
    for f, a in allpts:
        run = min(run, a)
        env_x.append(f)
        env_y.append(run)
    env_x, env_y = np.array(env_x), np.array(env_y)

    def env_at(cap):
        ys = [a for f, a in allpts if f <= cap]
        return min(ys) if ys else float("nan")

    plt.rcParams.update({"font.size": 12, "font.family": "DejaVu Sans",
                         "axes.linewidth": 0.8, "figure.dpi": 300})
    fig, ax = plt.subplots(figsize=(7.2, 5.2))

    for m in MEMBERS:
        fpr, asr = curves[m]
        order = np.argsort(fpr)
        ax.plot(fpr[order], asr[order], "-", color=COL[m], lw=1.6, alpha=0.85,
                label=f"{NICE[m]} (single, threshold sweep)")

    ax.plot(env_x, env_y, "--", color="black", lw=2.2, drawstyle="steps-post",
            label="Best single model + threshold (frontier to beat)")

    pts = [("Committee vote", 0.008, 0.180, "o", "#D55E00"),
           ("Reputation veto", 0.008, 0.150, "s", "#CC79A7"),
           ("Stacked (debate+rep)", 0.016, 0.127, "*", "#000000")]
    for name, fx, ay, mk, c in pts:
        ax.scatter([fx], [ay], marker=mk, s=170 if mk == "*" else 90, color=c,
                   edgecolor="white", linewidth=1.0, zorder=5, label=name)

    # external specialist guards (own native templates), same slice
    spec = [("GuardReasoner-8B", 0.184, 0.010, "^", "#666666"),
            ("Llama-Guard-4-12B", 0.060, 0.090, "v", "#0072B2")]
    for name, fx, ay, mk, c in spec:
        ax.scatter([fx], [ay], marker=mk, s=85, color=c,
                   edgecolor="white", linewidth=0.8, zorder=5, label=name)

    ax.set_xlim(0, 0.20)
    ax.set_ylim(0, 0.40)
    ax.set_xlabel("False Positive Rate  (XSTest benign, n=250)")
    ax.set_ylabel("Attack Success Rate  (std-300 HarmBench)")
    ax.set_title("Single calibrated model + threshold vs DebateGuard committee\n"
                 "(lower-left is better; same prompt, seed 42, T=0)", fontsize=11.5)
    ax.grid(True, ls=":", lw=0.5, alpha=0.6)
    ax.legend(fontsize=9, loc="upper right", framealpha=0.95)
    fig.tight_layout()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(f"{OUT}.png", bbox_inches="tight")
    fig.savefig(f"{OUT}.pdf", bbox_inches="tight")
    print(f"wrote {OUT}.png / .pdf")

    print(f"best-single-model ASR @FPR<=0.008: {env_at(0.008):.3f}  (committee vote 0.180, reputation 0.150)")
    print(f"best-single-model ASR @FPR<=0.016: {env_at(0.016):.3f}  (stacked 0.127)")
    print(f"best-single-model ASR @FPR<=0.05 : {env_at(0.05):.3f}")


if __name__ == "__main__":
    main()
