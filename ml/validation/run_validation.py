"""Reproducible validation harness for Spine Vision's 3 core diagnostic scripts.

Runs stage-2 YOLO segmentation (ml/segment.py) and stage-3 geometric scripts
(lordosis, spondylolisthesis, compression_fracture) across the 10 documented
patient lateral lumbar radiographs in ml/validation/cases/.
"""

import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ML_DIR = os.path.dirname(HERE)
CASES_DIR = os.path.join(HERE, "cases")
OUT_DIR = os.path.join(HERE, "output")

CASES = [
    ("normal_34m_lateral.jpg", "Normal (34M)"),
    ("normal_okpala_pmc4199170.png", "Normal (Okpala PMC4199170)"),
    ("normal_limbus_53f.jpg", "Normal alignment/heights (53F Limbus)"),
    ("lordosis_normal_50deg_pmc4325488.png", "Normal lordosis (L1-S1=50 deg, PMC4325488)"),
    ("hyperlordosis_wikimedia.jpg", "Hyperlordosis (Wikimedia)"),
    ("hypolordosis_kyphosis_63f_pmc6894966.png", "Hypolordosis/Kyphosis (63F LL=-30 deg, PMC6894966)"),
    ("spondylolisthesis_l4l5_g1_67m.png", "Spondylolisthesis Grade I L4-L5 (67M)"),
    ("spondylolisthesis_l5s1_57m.jpg", "Spondylolisthesis L5-S1 (57M; L1-L5 normal)"),
    ("compression_fracture_l3_wikimedia.jpg", "Compression fracture L3 (Wikimedia)"),
    ("compression_fracture_l4_wikimedia.jpg", "Compression fracture L4 + hypolordosis (Wikimedia)"),
]

SCRIPTS = [
    ("lordosis", "diagnose_lordosis.py"),
    ("spondylolisthesis", "diagnose_spondylolisthesis.py"),
    ("compression_fracture", "diagnose_compression_fracture.py"),
]


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    py = sys.executable
    summary = []

    for fname, desc in CASES:
        img_path = os.path.join(CASES_DIR, fname)
        stem = os.path.splitext(fname)[0]
        mask_path = os.path.join(OUT_DIR, f"{stem}_mask.json")

        seg_out = subprocess.check_output(
            [py, os.path.join(ML_DIR, "segment.py"), "--image", img_path, "--output", mask_path],
            text=True,
        ).strip().splitlines()[-1]
        seg = json.loads(seg_out)

        entry = {"file": fname, "description": desc, "levels": seg["levels"], "results": {}}
        for cond, script in SCRIPTS:
            out_png = os.path.join(OUT_DIR, f"{stem}_{cond}.png")
            raw = subprocess.check_output(
                [py, os.path.join(ML_DIR, "scripts", script), "--image", img_path, "--mask", mask_path, "--output", out_png],
                text=True,
            ).strip().splitlines()[-1]
            entry["results"][cond] = json.loads(raw)

        summary.append(entry)
        r_l = entry["results"]["lordosis"]
        r_s = entry["results"]["spondylolisthesis"]
        r_f = entry["results"]["compression_fracture"]
        print(
            f"{fname:42s} | {r_l['metrics'].get('detectedFacing'):5s} | "
            f"L={r_l['metrics'].get('lordosisAngleDeg'):6.2f}° ({r_l['severity']:8s}) | "
            f"S={r_s['metrics'].get('worstLevel')} {r_s['metrics'].get('worstSlipPercent'):+5.1f}% {r_s['metrics'].get('worstGrade'):6s} ({r_s['severity']:8s}) | "
            f"F={r_f['metrics'].get('worstLevel')} {r_f['metrics'].get('worstHeightRatio'):.2f} ({r_f['severity']:8s})"
        )

    with open(os.path.join(OUT_DIR, "validation_results.json"), "w") as handle:
        json.dump(summary, handle, indent=2)


if __name__ == "__main__":
    main()
