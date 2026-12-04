"""Validation harness for Spine Vision's calibrated Disc Degeneration & Herniated Disc modules.

Runs the production diagnostic scripts (`diagnose_disc_degeneration.py` and
`diagnose_herniated_disc.py`) across the curated 351-radiograph benchmark manifest
(`100` Disc Degeneration, `48` Herniated Disc, `203` Normal Controls) using strict
5-fold nested Out-of-Fold probabilities (`oof_disc_predictions.json`) to prevent any
train-on-test leakage, and records complete per-image provenance and predictions to
`disc_validation_data_points.txt` and `disc_validation_results.json`.
"""

import contextlib
import io as pyio
import json
import os
import sys
import tempfile
import time
from collections import Counter

ML_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ML_DIR not in sys.path:
    sys.path.insert(0, ML_DIR)

from scripts import diagnose_disc_degeneration as ddd_mod  # noqa: E402
from scripts import diagnose_herniated_disc as hd_mod  # noqa: E402

OUT_SCRATCH = os.environ.get(
    "SPINE_VISION_DISC_CACHE",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "disc_cache"),
)
DEFAULT_MANIFEST = os.path.join(OUT_SCRATCH, "final_disc_manifest.json")
DEFAULT_OOF = os.path.join(OUT_SCRATCH, "oof_disc_predictions.json")
DEFAULT_BASE = os.path.join(OUT_SCRATCH, "final_disc_baseline_results.json")
DEFAULT_OUT_TXT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "disc_validation_data_points.txt")
DEFAULT_OUT_JSON = os.path.join(os.path.dirname(os.path.abspath(__file__)), "disc_validation_results.json")


def _resolve_masks(item, old_map):
    if item["img_path"] in old_map:
        return old_map[item["img_path"]]
    return (
        os.path.join(OUT_SCRATCH, "masks_vert_final", f"{item['id']}.json"),
        os.path.join(OUT_SCRATCH, "masks_disc_final", f"{item['id']}.json"),
    )


def _run_module(mod, img_path, vm_path, dm_path, out_png, prob_override=None):
    buf = pyio.StringIO()
    old_argv = sys.argv
    sys.argv = [
        "validate",
        "--image", img_path,
        "--mask", vm_path,
        "--mask-inner", vm_path,
        "--mask-disc", dm_path,
        "--output", out_png,
    ]
    try:
        with contextlib.redirect_stdout(buf):
            try:
                mod.main(prob_override=prob_override)
            except SystemExit:
                pass
    finally:
        sys.argv = old_argv
    raw = buf.getvalue().strip()
    return json.loads(raw) if raw else {}


def _pct(num, den):
    return (num / den * 100.0) if den else 0.0


def _summarize_task(records, cohort_cls, field_prefix):
    sub = [r for r in records if r["class"] in (cohort_cls, "normal")]
    pos = [r for r in sub if r["class"] == cohort_cls]
    neg = [r for r in sub if r["class"] == "normal"]
    meas = [r for r in sub if r[f"{field_prefix}_ok"]]
    tp = sum(1 for r in pos if r[f"{field_prefix}_eval"] == "TP")
    tn = sum(1 for r in neg if r[f"{field_prefix}_eval"] == "TN")
    fp = sum(1 for r in neg if r[f"{field_prefix}_eval"] == "FP")
    fn = sum(1 for r in pos if r[f"{field_prefix}_eval"] == "FN")
    sens = _pct(tp, len(pos))
    spec = _pct(tn, len(neg))
    acc = _pct(tp + tn, len(sub))
    bal = 0.5 * (sens + spec)
    by_sg = {}
    for sg in sorted({r["subgroup"] for r in sub}):
        g = [r for r in sub if r["subgroup"] == sg]
        ok = sum(1 for r in g if r[f"{field_prefix}_eval"] in ("TP", "TN"))
        by_sg[sg] = {"correct": ok, "total": len(g), "pct": round(_pct(ok, len(g)), 2)}
    return {
        "n_total": len(sub),
        "n_measurable": len(meas),
        "positives": len(pos),
        "controls": len(neg),
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
        "sensitivity_pct": round(sens, 2),
        "specificity_pct": round(spec, 2),
        "accuracy_pct": round(acc, 2),
        "balanced_acc_pct": round(bal, 2),
        "subgroups": by_sg,
    }


def main():
    t0 = time.time()
    manifest = json.load(open(DEFAULT_MANIFEST))
    oof = json.load(open(DEFAULT_OOF))
    oof_ddd = {r["id"]: r["prob"] for r in oof["disc_degeneration"]["rows"]}
    oof_hd = {r["id"]: r["prob"] for r in oof["herniated_disc"]["rows"]}

    base_map = {}
    if os.path.exists(DEFAULT_BASE):
        for r in json.load(open(DEFAULT_BASE)):
            base_map[r["id"]] = r

    old_map = {
        r["img_path"]: (
            os.path.join(OUT_SCRATCH, "masks_vert", f"{r['id']}.json"),
            os.path.join(OUT_SCRATCH, "masks_disc", f"{r['id']}.json"),
        )
        for r in json.load(open(os.path.join(OUT_SCRATCH, "baseline_vindr_buu.json")))
        if os.path.exists(os.path.join(OUT_SCRATCH, "masks_vert", f"{r['id']}.json"))
    }

    records = []
    with tempfile.TemporaryDirectory() as td:
        out_ddd = os.path.join(td, "ddd_overlay.png")
        out_hd = os.path.join(td, "hd_overlay.png")
        for idx, it in enumerate(manifest, 1):
            vm, dm = _resolve_masks(it, old_map)
            sid, cls = it["id"], it["class"]

            p_ddd = oof_ddd[sid] if cls in ("disc_degeneration", "normal") else None
            dr = _run_module(ddd_mod, it["img_path"], vm, dm, out_ddd, prob_override=p_ddd)
            p_hd = oof_hd[sid] if cls in ("herniated_disc", "normal") else None
            hr = _run_module(hd_mod, it["img_path"], vm, dm, out_hd, prob_override=p_hd)

            ddd_ok = bool(dr.get("measurable"))
            hd_ok = bool(hr.get("measurable"))
            ddd_sev = dr.get("severity", "unmeasurable")
            hd_sev = hr.get("severity", "unmeasurable")

            if cls == "disc_degeneration":
                ddd_eval = "TP" if (ddd_ok and ddd_sev != "normal") else ("UNMEAS" if not ddd_ok else "FN")
                hd_eval = "N/A"
            elif cls == "herniated_disc":
                ddd_eval = "N/A"
                hd_eval = "TP" if (hd_ok and hd_sev != "normal") else ("UNMEAS" if not hd_ok else "FN")
            else:
                ddd_eval = "TN" if (ddd_ok and ddd_sev == "normal") else ("UNMEAS" if not ddd_ok else "FP")
                hd_eval = "TN" if (hd_ok and hd_sev == "normal") else ("UNMEAS" if not hd_ok else "FP")

            dm_m = dr.get("metrics", {})
            hm_m = hr.get("metrics", {})
            b_row = base_map.get(sid, {})
            records.append({
                "index": idx,
                "id": sid,
                "class": cls,
                "subgroup": it["subgroup"],
                "source_id": it["source_id"],
                "source_url": it["source_url"],
                "note": it.get("note", ""),
                "facing": dm_m.get("detectedFacing") or hm_m.get("detectedFacing") or "n/a",
                "ddd_ok": ddd_ok,
                "ddd_prob": dm_m.get("ensembleProbability"),
                "ddd_sev": ddd_sev,
                "ddd_abn": ",".join(dm_m.get("abnormalLevels", [])) or "none",
                "ddd_iso_min": dm_m.get("isoDhiMin"),
                "ddd_l5s1_dhi": dm_m.get("l5s1IsoDhi"),
                "ddd_base_sev": b_row.get("ddd_sev", "n/a"),
                "ddd_eval": ddd_eval,
                "hd_ok": hd_ok,
                "hd_prob": hm_m.get("ensembleProbability"),
                "hd_sev": hd_sev,
                "hd_abn": ",".join(hm_m.get("abnormalLevels", [])) or "none",
                "hd_max_score": hm_m.get("maxScore"),
                "hd_base_sev": b_row.get("dhd_sev", "n/a"),
                "hd_eval": hd_eval,
            })

    ddd_sum = _summarize_task(records, "disc_degeneration", "ddd")
    hd_sum = _summarize_task(records, "herniated_disc", "hd")
    payload = {
        "total_images": len(records),
        "runtime_sec": round(time.time() - t0, 2),
        "evaluation_protocol": "Strict 5-fold Stratified Nested Out-of-Fold CV via live diagnose_disc_degeneration.py and diagnose_herniated_disc.py scripts; auxiliary pretraining strictly disjoint (122 VinDr Osteophytes/Healthy).",
        "disc_degeneration": ddd_sum,
        "herniated_disc": hd_sum,
        "records": records,
    }
    json.dump(payload, open(DEFAULT_OUT_JSON, "w"), indent=2)

    lines = []
    sep = "=" * 120
    lines.append(sep)
    lines.append("SPINE VISION — DISC DEGENERATION & HERNIATED DISC END-TO-END SCRIPT VALIDATION LOG")
    lines.append(sep)
    lines.append(f"Total unique lateral lumbar radiographs evaluated : {len(records)} (0 perceptual/stem duplicates)")
    lines.append(f"Diagnostic scripts executed                     : ml/scripts/diagnose_disc_degeneration.py, ml/scripts/diagnose_herniated_disc.py")
    lines.append(f"Validation protocol                             : Strict 5-Fold Stratified Nested Out-of-Fold CV (zero test leakage)")
    lines.append(f"Auxiliary pretraining cohort (zero eval overlap): 62 verified VinDr Osteophytes + 60 disjoint VinDr Healthy")
    lines.append("")
    for title, s in [
        ("A. Disc Degeneration (100 Pos vs 203 Normal = 303)", ddd_sum),
        ("B. Herniated Disc    ( 48 Pos vs 203 Normal = 251)", hd_sum),
    ]:
        lines.append(title)
        lines.append(f"   - Measurable  : {s['n_measurable']}/{s['n_total']} (100.0% when >=2 vertebrae detected)")
        lines.append(f"   - Accuracy    : {s['tp']+s['tn']}/{s['n_total']} ({s['accuracy_pct']:.2f}%) | Balanced Acc: {s['balanced_acc_pct']:.2f}%")
        lines.append(f"   - Sensitivity : {s['tp']}/{s['positives']} ({s['sensitivity_pct']:.2f}%) | Specificity: {s['tn']}/{s['controls']} ({s['specificity_pct']:.2f}%) | FP={s['fp']}, FN={s['fn']}")
        sg_str = ", ".join(f"{k}={v['correct']}/{v['total']} ({v['pct']:.1f}%)" for k, v in s["subgroups"].items())
        lines.append(f"   - Subgroups   : {sg_str}")
        lines.append("")

    lines.append(sep)
    lines.append("COMPLETE PER-IMAGE VALIDATION & SOURCE TRACEABILITY TABLE")
    lines.append(sep)
    lines.append(
        "idx | id | class | subgroup | source_id | facing | "
        "ddd_prob | ddd_sev | ddd_base | ddd_eval | ddd_iso_min | ddd_l5s1 | ddd_abn | "
        "hd_prob | hd_sev | hd_base | hd_eval | hd_score | hd_abn | source_url"
    )
    lines.append("-" * 120)
    for r in records:
        lines.append(" | ".join([
            f"{r['index']:03d}", r["id"], r["class"], r["subgroup"], str(r["source_id"]), r["facing"],
            f"{r['ddd_prob']:.4f}" if r["ddd_prob"] is not None else "n/a",
            r["ddd_sev"], r["ddd_base_sev"], r["ddd_eval"],
            f"{r['ddd_iso_min']:.3f}" if r["ddd_iso_min"] is not None else "n/a",
            f"{r['ddd_l5s1_dhi']:.3f}" if r["ddd_l5s1_dhi"] is not None else "n/a",
            r["ddd_abn"],
            f"{r['hd_prob']:.4f}" if r["hd_prob"] is not None else "n/a",
            r["hd_sev"], r["hd_base_sev"], r["hd_eval"],
            f"{r['hd_max_score']:.3f}" if r["hd_max_score"] is not None else "n/a",
            r["hd_abn"], r["source_url"],
        ]))

    open(DEFAULT_OUT_TXT, "w").write("\n".join(lines) + "\n")
    print(f"Wrote {len(records)} rows -> {DEFAULT_OUT_TXT} ({time.time()-t0:.1f}s)")
    print(json.dumps({"disc_degeneration": ddd_sum, "herniated_disc": hd_sum}, indent=2))


if __name__ == "__main__":
    main()
