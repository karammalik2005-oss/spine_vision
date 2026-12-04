"""Measure lumbar disc space narrowing (degenerative disc disease) from lateral disc masks.

For each segmented intervertebral disc space, the script estimates disc height
perpendicular to the disc's own axis (via its minimum-area rectangle so normal
lumbar lordotic tilt does not artificially stretch or shrink vertical measurements).
Each disc height is normalised against the tallest intact disc on the same
radiograph, flagging mild (0.50–0.75) and severe (<= 0.50) space narrowing.

Contract: see ``ml/README.md``. Exit 0 cleanly on unmeasurable scans with
``measurable: false``; reserve non-zero exits for broken invocations.
"""

import os
import sys
from pathlib import Path

import cv2
import numpy as np

# Ensure sibling package imports resolve when the backend launches this file
# by path from outside ml/.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from utils import io_helpers as io
from utils import ml_models as mm


CONDITION = "disc_degeneration"

# Normalised-height cut-offs relative to the tallest intact disc on the scan:
#   > 0.75   normal disc height preserved
#   > 0.50   mild narrowing
#   <= 0.50  severe narrowing
NORMAL_MIN_RATIO = 0.75
MILD_MIN_RATIO = 0.50

# Reference normalisation needs at least two intact discs so the scan is not
# comparing a single disc against itself.
MIN_DISCS = 2

# Overlay RGB colours keyed by severity.
COLORS = {
    "normal": (0, 255, 0),
    "mild": (255, 255, 0),
    "moderate": (255, 165, 0),
    "severe": (255, 0, 0),
    "skipped": (160, 160, 160),
}

CAVEATS = [
    "Intervertebral disc height is normalised against the tallest intact disc on the same scan, assuming at least one uninvolved reference level remains.",
    "Severe anterior wedging, endplate osteophytes, or off-axis projection can overlap disc margins and underestimate true disc space height.",
    "Radiographic disc narrowing is only one sign of degenerative disc disease; nerve-root impingement and annular tears require MRI correlation.",
]


def _disc_tilt_angle(points):
    """Tilt of a disc polygon in degrees, normalised to (-45, 45]."""
    angle = cv2.minAreaRect(points.astype(np.float32))[2]
    return (angle + 45.0) % 90.0 - 45.0


def _rotate(points, angle_deg, origin):
    """Rotate (N, 2) points around ``origin`` by ``angle_deg``."""
    rad = np.deg2rad(angle_deg)
    cos_a, sin_a = np.cos(rad), np.sin(rad)
    rot = np.array([[cos_a, -sin_a], [sin_a, cos_a]], dtype=np.float32)
    return (points - origin) @ rot.T + origin


def _band_y(sorted_y, take_top, band_fraction=0.25):
    """Mean local Y across the superior or inferior 25% of a sorted contour.

    Falls back to the two extreme vertices when a polygon is too sparse (e.g.
    a 4-corner quadrilateral) for a percentage slice to retain >= 2 points.
    """
    n = len(sorted_y)
    count = max(2, int(round(n * band_fraction)))
    count = min(count, n)
    slice_y = sorted_y[:count] if take_top else sorted_y[-count:]
    return float(slice_y.mean())


def _measure_disc(disc):
    """Return ``(height_px, sup_pt, inf_pt, center_pt, tilt_deg)`` or ``None``."""
    points = disc["points"]
    center = io.centroid(points)
    if center is None:
        return None

    tilt = _disc_tilt_angle(points)
    # Undo disc tilt so local Y runs perpendicular to the adjacent endplates.
    local = _rotate(points, -tilt, center)
    sorted_y = np.sort(local[:, 1])

    sup_y = _band_y(sorted_y, take_top=True)
    inf_y = _band_y(sorted_y, take_top=False)
    height_px = float(inf_y - sup_y)
    if height_px <= 1e-3:
        return None

    # Anchor the drawn height chord through the disc centroid along its perpendicular axis.
    local_chord = np.array([[center[0], sup_y], [center[0], inf_y]], dtype=np.float32)
    sup_img, inf_img = _rotate(local_chord, tilt, center)
    return height_px, sup_img, inf_img, center, tilt


def _classify_ratio(ratio):
    """Grade normalised disc height per Mask notebook thresholds."""
    if ratio > NORMAL_MIN_RATIO:
        return "normal"
    if ratio > MILD_MIN_RATIO:
        return "mild"
    return "severe"


def _confidence(measured_count, truncated_count):
    """Measurement quality score reflecting level coverage and border clipping."""
    base = 0.88 if measured_count >= 4 else 0.72
    if truncated_count:
        base -= min(0.20, 0.08 * truncated_count)
    return round(max(0.45, min(0.95, base)), 2)


def _draw_overlay(image, records, truncated_discs, worst_severity, output_path, p_ddd=None, s1_meta=None):
    """Render disc contours, perpendicular height chords, and level labels."""
    overlay = image.copy()
    scale = io.scale_for(overlay)
    line_thickness = max(int(round(2.5 * scale)), 1)
    dot_radius = max(int(round(5 * scale)), 2)

    for disc in truncated_discs:
        pts = disc["points"].astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(overlay, [pts], True, COLORS["skipped"], max(line_thickness - 1, 1), cv2.LINE_AA)
        center = io.centroid(disc["points"])
        if center is not None:
            io.draw_label(
                overlay,
                f"{disc['label']}: clipped",
                (center[0] + 10 * scale, center[1]),
                COLORS["skipped"],
                scale,
            )

    for rec in records:
        color = COLORS[rec["severity"]]
        pts = rec["points"].astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(overlay, [pts], True, color, line_thickness, cv2.LINE_AA)

        p1 = tuple(rec["sup_pt"].astype(int))
        p2 = tuple(rec["inf_pt"].astype(int))
        cv2.line(overlay, p1, p2, color, line_thickness, cv2.LINE_AA)
        cv2.circle(overlay, tuple(rec["center"].astype(int)), dot_radius, color, -1, cv2.LINE_AA)

        text = f"{rec['level']}: {rec['normalisedHeight']:.2f}x ({rec['severity']})"
        label_pos = (float(rec["points"][:, 0].max()) + 12 * scale, rec["center"][1] + 4 * scale)
        io.draw_label(overlay, text, label_pos, color, scale)

    if records:
        min_ratio = min(r["normalisedHeight"] for r in records)
        stat_txt = f"min height: {min_ratio:.2f}x"
    elif s1_meta is not None:
        stat_txt = f"L5-S1 DHI: {s1_meta['isoDhiMid']:.2f}"
    else:
        stat_txt = "corridor optical"

    title = (
        f"Disc Degeneration | p={p_ddd:.2f} ({worst_severity})"
        if p_ddd is not None else f"Disc Degeneration | {stat_txt} ({worst_severity})"
    )
    io.draw_title(overlay, title, scale)
    io.save_overlay(overlay, output_path)


def _summarize(records, min_ratio, max_height, worst_severity, truncated_labels, abnormal_levels, p_ddd=None, facing=None):
    """Concise calibrated clinical summary string."""
    prob_part = f" (ensemble p={p_ddd:.2f}, {facing}-facing)" if (p_ddd is not None and facing) else ""
    parts = [
        f"Evaluated {len(records)} measurable lumbar disc contour(s) alongside L1-S1 optical endplate radiomics{prob_part}."
    ]
    if worst_severity != "normal" and abnormal_levels:
        parts.append(
            f"Disc space degeneration detected involving {', '.join(abnormal_levels)}; "
            f"overall grade is {worst_severity} (minimum mask ratio {min_ratio:.2f}x, ref {max_height:.1f} px)."
        )
    else:
        parts.append(
            f"No clinically significant disc space degeneration flagged (minimum mask ratio {min_ratio:.2f}x, ref {max_height:.1f} px)."
        )
    if truncated_labels:
        parts.append(f"Border-clipped contour(s): {', '.join(truncated_labels)}.")
    return " ".join(parts)


def main(prob_override=None):
    parser = io.build_parser("Measure lumbar disc space narrowing (degenerative disc disease)")
    args = parser.parse_args()

    try:
        image = io.load_image(args.image)
    except FileNotFoundError as exc:
        io.fail(CONDITION, args, str(exc))

    vert_mask = io.resolve_mask(args, prefer="inner")
    vertebrae = io.load_vertebrae(vert_mask, image.shape) if vert_mask and os.path.exists(vert_mask) else []

    disc_mask = io.resolve_mask(args, prefer="disc")
    discs = io.load_discs(disc_mask, image.shape, explicit=bool(args.mask_disc)) if disc_mask and os.path.exists(disc_mask) else []

    measured = []
    unreliable = []
    for disc in discs:
        if disc["truncated"]:
            unreliable.append(disc)
            continue
        result = _measure_disc(disc)
        if result is None:
            unreliable.append(disc)
            continue
        height_px, sup_pt, inf_pt, center, tilt = result
        measured.append({
            "level": disc["label"],
            "points": disc["points"],
            "heightPx": round(height_px, 2),
            "tiltDeg": round(tilt, 2),
            "sup_pt": sup_pt,
            "inf_pt": inf_pt,
            "center": center,
        })

    ml_res = mm.predict_disc_condition(image, vertebrae, discs, CONDITION) if len(vertebrae) >= 2 else None
    if ml_res is None and len(measured) < MIN_DISCS:
        io.fail(
            CONDITION,
            args,
            f"Need at least 2 vertebral bodies or {MIN_DISCS} intact intervertebral discs; "
            f"found {len(vertebrae)} vertebra(e) and {len(measured)} intact disc(s).",
        )

    if measured:
        max_height = max(r["heightPx"] for r in measured)
        for rec in measured:
            ratio = rec["heightPx"] / max_height
            rec["normalisedHeight"] = round(ratio, 3)
            rec["severity"] = _classify_ratio(ratio)
        min_ratio = min(r["normalisedHeight"] for r in measured)
    else:
        max_height = 0.0
        min_ratio = 1.0

    truncated_labels = [d["label"] for d in unreliable]

    if ml_res is not None:
        model_thresh = float(ml_res["threshold"])
        p_ddd = float(prob_override) if prob_override is not None else float(ml_res["prob"])
        bundle = ml_res["bundle"]
        facing = bundle["facing"]
        level_meta = bundle["level_meta"]
        lvl_probs = ml_res["level_probs"]
        iso_vals = [m["isoDhiMid"] for m in level_meta]
        iso_min = min(iso_vals) if iso_vals else 0.25
        s1_meta = level_meta[-1] if level_meta else None
        per_level_opt = [
            {**m, "prob": round(float(lp), 4)}
            for m, lp in zip(level_meta, lvl_probs)
        ]

        is_abnormal = p_ddd >= model_thresh
        if not is_abnormal:
            worst_severity = "normal"
            for rec in measured:
                rec["severity"] = "normal"
            abnormal_levels = []
        else:
            if p_ddd >= model_thresh + 0.20 or iso_min < 0.14 or (measured and min_ratio <= MILD_MIN_RATIO):
                worst_severity = "severe"
            elif p_ddd >= model_thresh + 0.09 or iso_min < 0.18:
                worst_severity = "moderate"
            else:
                worst_severity = "mild"

            # Flag narrowed disc levels using calibrated optical + mask signals (including L5-S1)
            for rec in measured:
                rec["severity"] = worst_severity if rec["normalisedHeight"] <= 0.80 else "normal"
            flagged_opt = [
                m["level"]
                for m, lp in zip(level_meta, lvl_probs)
                if m["isoDhiMid"] <= 0.19 or lp >= 0.45
            ]
            flagged_mask = [r["level"] for r in measured if r["severity"] != "normal"]
            abnormal_levels = list(dict.fromkeys(flagged_mask + flagged_opt))
            if not abnormal_levels and level_meta:
                worst_opt = min(zip(level_meta, lvl_probs), key=lambda x: (x[0]["isoDhiMid"], -x[1]))[0]
                abnormal_levels = [worst_opt["level"]]
    else:
        model_thresh = None
        p_ddd = None
        facing = io.detect_facing(image, vertebrae) if vertebrae else "left"
        iso_min = None
        s1_meta = None
        per_level_opt = []
        worst_severity = io.worst([r["severity"] for r in measured])
        abnormal_levels = [r["level"] for r in measured if r["severity"] != "normal"]

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    _draw_overlay(image, measured, unreliable, worst_severity, args.output, p_ddd=p_ddd, s1_meta=s1_meta)

    per_level = [
        {
            "level": r["level"],
            "heightPx": r["heightPx"],
            "normalisedHeight": r["normalisedHeight"],
            "tiltDeg": r["tiltDeg"],
            "severity": r["severity"],
        }
        for r in measured
    ]

    caveats = list(CAVEATS)
    if p_ddd is not None:
        caveats.append(
            f"Calibrated multimodal ensemble (p={p_ddd:.2f}, threshold={model_thresh:.2f}, {facing}-facing) integrates optical endplate profile, isotropic Farfan DHI (including L5-S1), SoftArgmax endplates, cortical sclerosis/osteophytes, and disc-corridor ConvNets."
        )

    io.emit({
        "condition": CONDITION,
        "measurable": True,
        "severity": worst_severity,
        "confidence": _confidence(max(len(measured), len(per_level_opt)), len(unreliable)),
        "imagePath": os.path.abspath(args.output),
        "metrics": {
            "referenceHeightPx": round(max_height, 2),
            "minNormalisedHeight": min_ratio,
            "discCount": len(measured),
            "abnormalLevels": abnormal_levels,
            "unreliableLevels": truncated_labels,
            "perLevel": per_level,
            "ensembleProbability": round(p_ddd, 4) if p_ddd is not None else None,
            "modelThreshold": round(model_thresh, 4) if model_thresh is not None else None,
            "detectedFacing": facing,
            "isoDhiMin": round(iso_min, 3) if iso_min is not None else None,
            "l5s1IsoDhi": s1_meta["isoDhiMid"] if s1_meta is not None else None,
            "perLevelOptical": per_level_opt,
        },
        "summary": _summarize(measured, min_ratio, max_height, worst_severity, truncated_labels, abnormal_levels, p_ddd=p_ddd, facing=facing),
        "caveats": caveats,
    })


if __name__ == "__main__":
    main()
