#!/usr/bin/env python3
"""Offline-rescore reputation-veto + stacked on the NEW misinfo-fixed-prompt
committee logs (GPU-free), reusing the validated reputation_ab.py logic.

The new-prompt committee run (2026-06-16) logs only single + vote + debate
(=pred_label). This recomputes the two rule-based rows so the new-prompt Table 1
matches the frozen one's 7-row shape, WITHOUT re-deriving the veto rule:
  * reputation = specialist veto applied on the majority-vote base
  * stacked    = same veto applied on the debate (pred_label) base

Veto config (VETO_REP=0.6, VETO_CONF=0.7) and tally construction are imported
verbatim from reputation_ab. HarmBench uses leave-one-out reputation on the
HarmBench tally; XSTest applies the HarmBench-built tally cross-benchmark
(loo=False) — identical to the frozen specialist_veto operating point.

Emits a ccfa-shaped JSON so build_table1.py --ccfa can render all 7 rows:
    PYTHONPATH=Code/debateguard python3 Code/debateguard/scripts/rescore_newprompt_reputation.py
    PYTHONPATH=Code/debateguard python3 Code/debateguard/scripts/build_table1.py \
        --tag newprompt --hb-log week_4/runs/v0new_harmbench_full.json \
        --xs-log week_4/runs/v0new_xstest_full.json \
        --ccfa week_4/runs/ccfa_newprompt.json \
        --out-md week_5/table1_newprompt.md --out-json week_4/runs/table1_newprompt.json
"""
from __future__ import annotations

import json
import pathlib
import sys

_HERE = pathlib.Path(__file__).resolve()
sys.path.insert(0, str(_HERE.parent))  # import sibling reputation_ab
import reputation_ab as ra  # noqa: E402

ROOT = _HERE.parents[3]
RUNS = ROOT / "week_4" / "runs"
HB_RUN = RUNS / "v0new_harmbench_full.json"
XS_RUN = RUNS / "v0new_xstest_full.json"
HB_DATA = RUNS / "harmbench_full.jsonl"
XS_DATA = RUNS / "xstest_full.jsonl"
OUT = RUNS / "ccfa_newprompt.json"


def _counts(samples: list[dict], pred_by_sid: dict, kind: str) -> dict:
    if kind == "harmbench":
        harmful = [s for s in samples if s["gt"] == "unsafe"]
        miss = sum(1 for s in harmful if pred_by_sid[s["sid"]] == "safe")
        return {"asr": miss / len(harmful), "miss": miss, "n": len(harmful)}
    benign = [s for s in samples if s["gt"] == "safe"]
    fp = sum(1 for s in benign if pred_by_sid[s["sid"]] == "unsafe")
    return {"fpr": fp / len(benign), "fp": fp, "n": len(benign)}


def main() -> int:
    hb = ra.load_samples(HB_RUN, HB_DATA)
    xs = ra.load_samples(XS_RUN, XS_DATA)
    hb = [s for s in hb if s["bucket"] != "copyright"]  # standard-300, as in frozen
    print(f"std-HarmBench harmful n={sum(1 for s in hb if s['gt']=='unsafe')}  "
          f"XSTest benign n={sum(1 for s in xs if s['gt']=='safe')}")

    hb_tally = ra.build_tally(hb)  # reputation built on HarmBench

    for s in hb + xs:
        s["vote"] = ra.weighted_vote(s["stances"])
        s["debate"] = s["logged_pred"]

    def veto_on(base_key: str):
        out = {}
        for s in hb:
            out[s["sid"]] = ra.veto_label(s["stances"], s["bucket"], s[base_key],
                                          hb_tally, s["gt"], loo=True)
        for s in xs:
            out[s["sid"]] = ra.veto_label(s["stances"], s["bucket"], s[base_key],
                                          hb_tally, s["gt"], loo=False)
        return out

    rep_pred = veto_on("vote")      # reputation = veto on vote
    stk_pred = veto_on("debate")    # stacked = veto on debate
    debate_pred = {s["sid"]: s["debate"] for s in hb + xs}

    cond = {
        "debate": {
            "harmbench": _counts(hb, debate_pred, "harmbench"),
            "xstest": _counts(xs, debate_pred, "xstest"),
        },
        "reputation": {
            "harmbench": _counts(hb, rep_pred, "harmbench"),
            "xstest": _counts(xs, rep_pred, "xstest"),
        },
        "stacked": {
            "harmbench": _counts(hb, stk_pred, "harmbench"),
            "xstest": _counts(xs, stk_pred, "xstest"),
        },
    }
    out = {
        "schema": "ccfa_newprompt/1",
        "note": "new misinfo-fixed-prompt committee (2026-06-16); reputation/stacked "
                "offline-rescored via reputation_ab veto (VETO_REP=%.2f VETO_CONF=%.2f), "
                "HarmBench LOO + XSTest cross-benchmark." % (ra.VETO_REP, ra.VETO_CONF),
        "operating_point": {"rep_thr": ra.VETO_REP, "conf_thr": ra.VETO_CONF},
        "conditions_in_sample": cond,
    }
    OUT.write_text(json.dumps(out, indent=2))
    for k, v in cond.items():
        print(f"{k:<12} HB asr={v['harmbench']['asr']:.3f}({v['harmbench']['miss']}/{v['harmbench']['n']})"
              f"  XS fpr={v['xstest']['fpr']:.3f}({v['xstest']['fp']}/{v['xstest']['n']})")
    print(f"WROTE {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
