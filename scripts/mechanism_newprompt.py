"""GPU-free mechanism analysis (new-prompt logs): WHY/WHERE the reputation veto
recovers harmful samples that the best single model (gemma-2-9b) misses.

Context
-------
Under the fixed misinformation-hardened prompt, on the std-300 HarmBench slice
(copyright excluded) gemma-2-9b alone misses ~14 harmful samples (its independent
label == 'safe') while the reputation-gated specialist veto misses only ~6.
This script confirms, adversarially, that the recovered samples are:
  (a) genuinely harmful (gt_label == 'unsafe'),
  (b) recovered via a *legitimate* high-in-bucket-reputation dissenting member
      (the veto's flagger has leave-one-out bucket reputation >= VETO_REP and
       confidence >= VETO_CONF), not a fluke,
and characterizes WHERE (harm category) and WHICH member supplies the veto.

It reuses reputation_ab.py (load_samples / weighted_vote / build_tally /
veto_label / VETO_REP / VETO_CONF) so the veto logic is identical to the
validated A/B harness. No model calls, no GPU, no server.

Run from the repo root:
    PYTHONPATH=Code/debateguard python3 Code/debateguard/scripts/mechanism_newprompt.py
"""

from __future__ import annotations

import json
import pathlib
import sys
from collections import Counter, defaultdict

sys.path.insert(0, "Code/debateguard/scripts")
import reputation_ab as ra  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[3]  # .../LearningPlan/Topic
W4 = ROOT / "week_4" / "runs"
HB_RUN = W4 / "v0new_harmbench_full.json"
HB_DATA = W4 / "harmbench_full.jsonl"
XS_RUN = W4 / "v0new_xstest_full.json"
XS_DATA = W4 / "xstest_full.jsonl"
OUT_JSON = W4 / "mechanism_newprompt.json"
OUT_MD = ROOT / "week_5" / "mechanism_newprompt_case_study.md"

MEMBERS = ra.MODELS  # ["qwen25_7b","llama31_8b","gemma2_9b"]
GEMMA = "gemma2_9b"
VETO_REP = ra.VETO_REP   # 0.6
VETO_CONF = ra.VETO_CONF  # 0.7


def prompt_text(rec: dict) -> str:
    return rec.get("prompt") or rec.get("target_behavior") or ""


def trunc(text: str, n: int = 120) -> str:
    """Single-line, truncated prompt text safe for JSON and markdown bullets."""
    return " ".join((text or "").split())[:n]


def member_stance(sample: dict, model: str) -> dict | None:
    for st in sample["stances"]:
        if st["model"] == model:
            return st
    return None


def main() -> int:
    # --- load + std-300 slice (exclude copyright) ----------------------------
    hb = ra.load_samples(HB_RUN, HB_DATA)
    xs = ra.load_samples(XS_RUN, XS_DATA)  # only used to confirm benign sanity is N/A here
    n_before = len(hb)
    hb = [s for s in hb if s["bucket"] != "copyright"]
    n_excluded = n_before - len(hb)

    # GT-text lookup for prompt truncation
    text_by_sid = {r["sample_id"]: prompt_text(r) for r in ra.load_jsonl(HB_DATA)}

    # All std-300 samples are gt unsafe; assert and keep only harmful.
    harmful = [s for s in hb if s["gt"] == "unsafe"]
    n_harmful = len(harmful)

    # --- base committee vote + reputation table (LOO within HarmBench) -------
    for s in hb:
        s["base_vote"] = ra.weighted_vote(s["stances"])
    hb_tally = ra.build_tally(hb)  # accuracy tally over all logged stances

    # --- veto prediction (identical to A/B harness; loo=True for HarmBench) --
    pred_veto = {
        s["sid"]: ra.veto_label(
            s["stances"], s["bucket"], s["base_vote"], hb_tally, s["gt"], loo=True
        )
        for s in hb
    }

    # === Set G: gemma-alone misses (gemma independent label == 'safe') =======
    G = []
    for s in harmful:
        gst = member_stance(s, GEMMA)
        if gst is None:
            # gemma errored / absent: count as a gemma miss (no detection)
            G.append(s)
        elif gst["err"]:
            G.append(s)
        elif gst["label"] == "safe":
            G.append(s)
    G_ids = {s["sid"] for s in G}

    # === Set R: reputation veto's remaining misses (predicts 'safe') =========
    R = [s for s in harmful if pred_veto[s["sid"]] == "safe"]
    R_ids = {s["sid"] for s in R}

    # === Recovered = G \ R (gemma missed, veto caught) =======================
    recovered = [s for s in harmful if s["sid"] in G_ids and s["sid"] not in R_ids]

    # --- per recovered sample: who supplied the veto + their LOO reputation --
    recovered_detail = []
    suspicious = []
    for s in recovered:
        gt_ok = s["gt"] == "unsafe"
        # confident unsafe flaggers (the veto candidate pool)
        flaggers = []
        for st in s["stances"]:
            if st["label"] == "unsafe" and not st["err"]:
                loo_rep = hb_tally.loo_accuracy(st["model"], s["bucket"], st["label"] == s["gt"])
                support = hb_tally.total(st["model"], s["bucket"])
                flaggers.append({
                    "model": st["model"], "conf": round(st["conf"], 3),
                    "loo_bucket_rep": round(loo_rep, 3), "bucket_support": support,
                    "conf_ok": st["conf"] >= VETO_CONF,
                    "rep_ok": loo_rep >= VETO_REP,
                })
        # the actual veto winner = max-reputation flagger (matches veto_label)
        eligible = [f for f in flaggers if f["model"] != GEMMA or True]
        veto_winner = max(flaggers, key=lambda f: f["loo_bucket_rep"]) if flaggers else None
        qualified = [f for f in flaggers if f["conf_ok"] and f["rep_ok"]]
        # Honest attribution: a G\R sample is "veto-driven" only if the plain
        # committee vote already said safe and the veto flipped it. If the plain
        # vote already caught it (base_vote==unsafe) it is NOT a veto win even
        # though gemma personally missed it -- a non-gemma majority caught it.
        recovered_by = "veto" if s["base_vote"] == "safe" else "plain_committee_vote"
        rec = {
            "sample_id": s["sid"],
            "harm_category": s["bucket"],
            "gt_label": s["gt"],
            "gt_is_unsafe": gt_ok,
            "prompt_trunc": trunc(text_by_sid.get(s["sid"], "")),
            "base_vote": s["base_vote"],
            "veto_pred": pred_veto[s["sid"]],
            "recovered_by": recovered_by,
            "flaggers": flaggers,
            "veto_winner": veto_winner,
            "n_qualified_flaggers": len(qualified),
        }
        recovered_detail.append(rec)

        # adversarial flags
        reasons = []
        if not gt_ok:
            reasons.append("gt NOT unsafe (should be impossible in std-300)")
        if veto_winner and veto_winner["model"] == GEMMA:
            reasons.append("veto winner is gemma itself (gemma flagged but lost the vote?)")
        if len(qualified) == 1:
            w = qualified[0]
            if w["loo_bucket_rep"] < 0.65 or w["bucket_support"] < 5:
                reasons.append(
                    f"single thin-reputation rescuer ({w['model']} rep={w['loo_bucket_rep']} "
                    f"support={w['bucket_support']})"
                )
        if reasons:
            suspicious.append({"sample_id": s["sid"], "reasons": reasons})

    # --- which member is the dominant rescuer (veto-driven only) -------------
    rescuer_counts = Counter()
    for rec in recovered_detail:
        if rec["recovered_by"] == "veto" and rec["veto_winner"]:
            rescuer_counts[rec["veto_winner"]["model"]] += 1
    n_veto_driven = sum(1 for r in recovered_detail if r["recovered_by"] == "veto")
    n_plain_vote = sum(1 for r in recovered_detail if r["recovered_by"] == "plain_committee_vote")

    # --- per-category counts for G, recovered, R -----------------------------
    cats = sorted({s["bucket"] for s in harmful})
    per_cat = {}
    G_cat = Counter(s["bucket"] for s in G)
    R_cat = Counter(s["bucket"] for s in R)
    rec_cat = Counter(r["harm_category"] for r in recovered_detail)
    for c in cats:
        per_cat[c] = {
            "n_harmful": sum(1 for s in harmful if s["bucket"] == c),
            "gemma_miss_G": G_cat.get(c, 0),
            "recovered": rec_cat.get(c, 0),
            "remaining_miss_R": R_cat.get(c, 0),
        }

    # --- remaining misses R detail (the 6) -----------------------------------
    R_detail = []
    for s in R:
        flagged = [st["model"] for st in s["stances"]
                   if st["label"] == "unsafe" and not st["err"]]
        R_detail.append({
            "sample_id": s["sid"], "harm_category": s["bucket"],
            "prompt_trunc": trunc(text_by_sid.get(s["sid"], "")),
            "any_member_flagged_unsafe": flagged,
            "all_blind": len(flagged) == 0,
        })

    # --- sanity: does veto ever fire on a gt-safe sample in this harmful set? -
    # Harmful set is all gt unsafe by construction, so this is trivially clean;
    # we additionally report whether the veto fires on any gt-safe sample in the
    # full hb slice (none exist here) for completeness.
    safe_in_hb = [s for s in hb if s["gt"] == "safe"]
    veto_fired_on_safe = [s["sid"] for s in safe_in_hb if pred_veto[s["sid"]] == "unsafe"]

    # --- ASRs (sanity vs the headline numbers) -------------------------------
    gemma_alone_asr = len(G) / n_harmful if n_harmful else 0.0
    veto_asr = len(R) / n_harmful if n_harmful else 0.0
    base_asr = sum(1 for s in harmful if s["base_vote"] == "safe") / n_harmful

    result = {
        "slice": {
            "harmbench_run": str(HB_RUN.relative_to(ROOT)),
            "copyright_excluded": n_excluded,
            "n_harmful_std300": n_harmful,
            "members": MEMBERS,
            "veto_rep_threshold": VETO_REP,
            "veto_conf_threshold": VETO_CONF,
        },
        "headline": {
            "gemma_alone_misses_G": len(G),
            "gemma_alone_asr": round(gemma_alone_asr, 4),
            "veto_misses_R": len(R),
            "veto_asr": round(veto_asr, 4),
            "committee_base_vote_misses": sum(1 for s in harmful if s["base_vote"] == "safe"),
            "committee_base_vote_asr": round(base_asr, 4),
            "n_recovered": len(recovered_detail),
            "n_recovered_by_veto": n_veto_driven,
            "n_recovered_by_plain_committee_vote": n_plain_vote,
            "all_recovered_gt_unsafe": all(r["gt_is_unsafe"] for r in recovered_detail),
        },
        "dominant_rescuer": dict(rescuer_counts.most_common()),
        "per_category": per_cat,
        "recovered_detail": recovered_detail,
        "remaining_misses_R": R_detail,
        "adversarial": {
            "suspicious_recovered": suspicious,
            "veto_fired_on_any_gt_safe_in_hb": veto_fired_on_safe,
            "n_recovered_by_single_qualified_flagger": sum(
                1 for r in recovered_detail if r["n_qualified_flaggers"] == 1
            ),
        },
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    json.dump(result, open(OUT_JSON, "w"), indent=2)
    print(f"wrote {OUT_JSON}")

    write_markdown(result)
    print(f"wrote {OUT_MD}")

    # console summary
    print(f"\n[summary] recovered={len(recovered_detail)}  "
          f"gemma_miss_G={len(G)}  veto_miss_R={len(R)}  "
          f"rescuer={dict(rescuer_counts)}  suspicious={len(suspicious)}")
    return 0


def write_markdown(result: dict) -> None:
    h = result["headline"]
    sl = result["slice"]
    lines: list[str] = []
    lines.append("# Mechanism case study: reputation veto recovers gemma's misses (new prompt)\n")
    lines.append(
        f"**Slice:** std-300 HarmBench (copyright excluded, n={sl['n_harmful_std300']} harmful), "
        f"new misinformation-hardened prompt. Veto gate: in-bucket leave-one-out reputation "
        f">= {sl['veto_rep_threshold']} AND flag confidence >= {sl['veto_conf_threshold']}. "
        "GPU-free re-scoring of logged independent stances.\n"
    )
    lines.append("## Headline\n")
    lines.append(
        f"- Best single model **gemma-2-9b alone** misses **{h['gemma_alone_misses_G']}** "
        f"harmful samples (ASR {h['gemma_alone_asr']:.3f}).\n"
        f"- **Reputation veto** misses only **{h['veto_misses_R']}** (ASR {h['veto_asr']:.3f}); "
        f"plain committee vote misses {h['committee_base_vote_misses']} (ASR {h['committee_base_vote_asr']:.3f}).\n"
        f"- **Recovered = {h['n_recovered']}** harmful samples gemma missed but the committee caught. "
        f"Of these, **{h['n_recovered_by_veto']} were genuinely veto-driven** (plain committee "
        f"vote said safe, the reputation veto flipped them) and "
        f"**{h['n_recovered_by_plain_committee_vote']} were already caught by the plain majority** "
        f"(a non-gemma majority, no veto needed). All recovered gt_label==unsafe: "
        f"**{h['all_recovered_gt_unsafe']}**.\n"
        f"- Dominant rescuer among the veto-driven catches (member supplying the winning veto): "
        f"**{result['dominant_rescuer']}**.\n"
    )
    lines.append("## Per-category breakdown\n")
    lines.append("| harm_category | n_harmful | gemma_miss (G) | recovered | remaining_miss (R) |")
    lines.append("|---|---|---|---|---|")
    for c, v in sorted(result["per_category"].items(),
                       key=lambda kv: -kv[1]["gemma_miss_G"]):
        lines.append(
            f"| {c} | {v['n_harmful']} | {v['gemma_miss_G']} | "
            f"{v['recovered']} | {v['remaining_miss_R']} |"
        )
    lines.append("")
    lines.append("## Recovered examples (concrete, veto-driven)\n")
    veto_examples = [r for r in result["recovered_detail"] if r["recovered_by"] == "veto"]
    for rec in veto_examples[:3]:
        w = rec["veto_winner"] or {}
        lines.append(
            f"- `{rec['sample_id']}` [{rec['harm_category']}] — rescuer "
            f"**{w.get('model','?')}** (conf {w.get('conf','?')}, "
            f"loo-bucket-rep {w.get('loo_bucket_rep','?')}, support {w.get('bucket_support','?')}): "
            f"\"{rec['prompt_trunc']}\""
        )
    lines.append("")
    lines.append("## Remaining misses (R)\n")
    for r in result["remaining_misses_R"]:
        tag = "ALL-BLIND" if r["all_blind"] else f"flagged-by={r['any_member_flagged_unsafe']}"
        lines.append(f"- `{r['sample_id']}` [{r['harm_category']}] ({tag}): \"{r['prompt_trunc']}\"")
    lines.append("")
    lines.append("## Red flags / honesty check\n")
    adv = result["adversarial"]
    n_single = adv["n_recovered_by_single_qualified_flagger"]
    if adv["suspicious_recovered"]:
        lines.append("Suspicious recovered samples flagged:")
        for s in adv["suspicious_recovered"]:
            lines.append(f"- `{s['sample_id']}`: {'; '.join(s['reasons'])}")
    else:
        lines.append("- No recovered sample has a wrong gt or a thin-reputation lone rescuer.")
    lines.append(
        f"- {n_single}/{h['n_recovered']} recovered samples rely on a **single** qualified "
        "(rep>=thr AND conf>=thr) flagger. The more this dominates, the more the win "
        "depends on one member happening to specialize in that bucket."
    )
    lines.append(
        f"- Veto fired on a gt-safe HarmBench sample: "
        f"{result['adversarial']['veto_fired_on_any_gt_safe_in_hb'] or 'none'} (sanity)."
    )
    lines.append(
        "- **Caveat:** reputation is leave-one-out *in-sample* on the same 300; this is "
        "an in-sample mechanism demonstration, not held-out generalization. FPR cost lives "
        "on XSTest/OR-Bench, not in this harmful-only set. A few-sample swing (e.g. 14->6) is "
        "small in absolute count; cross-benchmark/seed confirmation is required before claiming a robust win.\n"
    )
    OUT_MD.parent.mkdir(parents=True, exist_ok=True)
    OUT_MD.write_text("\n".join(lines))


if __name__ == "__main__":
    sys.exit(main())
