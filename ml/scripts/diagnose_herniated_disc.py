"""Screen for lumbar disc herniation using posterior disc protrusion and contour curvature.

Fits a linear reference line along the posterior margins of the lumbar
vertebral bodies, smooths each intervertebral disc contour, measures how far
the disc extends posteriorly past that reference line (normalised by disc width),
and combines it with 90th-percentile posterior turning-angle curvature:

    score = 0.7 * (protrusion_px / disc_width_px) + 0.3 * (curv_p90 / pi)

Thresholds follow the Mask prototype (Cell 13):
  * <= 0.20  normal
  * <= 0.35  moderate (suspicious posterior bulge / protrusion)
  * >  0.35  severe (herniation likely)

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


CONDITION = "herniated_disc"

NORMAL_MAX_SCORE = 0.20
SUSPICIOUS_MAX_SCORE = 0.35
MIN_VERTEBRAE = 2

COLORS = {
    "normal": (0, 255, 0),
    "mild": (255, 255, 0),
    "moderate": (255, 165, 0),
    "severe": (255, 0, 0),
    "reference": (0, 220, 255),
    "skipped": (160, 160, 160),
}

CAVEATS = [
    "Lateral radiographs only capture vertebral and disc silhouette margins; soft-tissue nucleus pulposus herniation cannot be confirmed directly without MRI.",
    "Posterior orientation is auto-detected from lumbar concavity (supporting both left- and right-facing radiographs), and multimodal evaluation includes L5-S1.",
    "Severe spondylolisthesis, osteophytes, or rotational projection can shift posterior alignment and influence protrusion estimates.",
]


def _posterior_line(vertebrae, facing="left"):
    """Fit ``x(y) = slope * y + intercept`` along posterior vertebral borders.

    Prefers non-truncated vertebral bodies when at least two are intact so
    crop-edge clipping does not pull the reference line. Automatically adapts
    to left-facing (posterior = max x) and right-facing (posterior = min x) views.
    """
    intact = [v for v in vertebrae if not v["truncated"]]
    source = intact if len(intact) >= MIN_VERTEBRAE else vertebrae

    anchors = []
    for vert in source:
        pts = vert["points"]
        # Use up to 5 posterior points on dense COCO contours, or at least 2 on sparse quads.
        k = max(2, min(5, len(pts) // 3))
        order = np.argsort(pts[:, 0])
        post_pts = pts[order][-k:] if facing == "left" else pts[order][:k]
        anchors.append(post_pts.mean(axis=0))

    if len(anchors) < MIN_VERTEBRAE:
        return None, None

    anchors = np.asarray(anchors, dtype=np.float32)
    anchors = anchors[np.argsort(anchors[:, 1])]

    if len(np.unique(np.round(anchors[:, 1], 1))) < 2:
        slope, intercept = 0.0, float(anchors[:, 0].mean())
    else:
        slope, intercept = np.polyfit(anchors[:, 1], anchors[:, 0], 1)

    return (float(slope), float(intercept)), anchors


def _posterior_curvature(points):
    """90th-percentile turning angle (radians) along a posterior point loop."""
    if len(points) < 3:
        return 0.0

    angles = []
    n = len(points)
    for idx in range(n):
        v1 = points[idx] - points[idx - 1]
        v2 = points[(idx + 1) % n] - points[idx]
        denom = float(np.linalg.norm(v1) * np.linalg.norm(v2)) + 1e-6
        cos_theta = np.clip(float(np.dot(v1, v2)) / denom, -1.0, 1.0)
        angles.append(float(np.arccos(cos_theta)))

    return float(np.percentile(angles, 90))


def _grade_score(score):
    """Map combined protrusion + curvature score to Schema severity."""
    if score <= NORMAL_MAX_SCORE:
        return "normal"
    if score <= SUSPICIOUS_MAX_SCORE:
        return "moderate"
    return "severe"


def _measure_disc(disc, line_params, facing="left"):
    """Compute protrusion and curvature metrics for one intact disc polygon."""
    pts = disc["points"].astype(np.float32)
    approx = cv2.approxPolyDP(pts, epsilon=2.0, closed=True).reshape(-1, 2)
    smoothed = approx if len(approx) >= 3 else pts

    center = io.centroid(smoothed)
    if center is None:
        return None

    width_px = io.polygon_width(smoothed)
    if width_px <= 1e-3:
        return None

    slope, intercept = line_params
    ref_x = slope * float(center[1]) + intercept
    post_x = float(smoothed[:, 0].max()) if facing == "left" else float(smoothed[:, 0].min())
    protrusion_px = (post_x - ref_x) if facing == "left" else (ref_x - post_x)
    protrusion_ratio = protrusion_px / max(width_px, 1e-5)

    mean_x = float(smoothed[:, 0].mean())
    post_region = smoothed[smoothed[:, 0] > mean_x] if facing == "left" else smoothed[smoothed[:, 0] < mean_x]
    if len(post_region) < 5:
        post_region = smoothed

    robust_curv = _posterior_curvature(post_region)
    norm_curv = robust_curv / float(np.pi)
    score = protrusion_ratio * 0.7 + norm_curv * 0.3

    return {
        "level": disc["label"],
        "points": smoothed,
        "center": center,
        "ref_x": ref_x,
        "post_x": post_x,
        "protrusionPx": round(protrusion_px, 2),
        "protrusionRatio": round(protrusion_ratio, 3),
        "curvature": round(norm_curv, 3),
        "score": round(score, 3),
        "severity": _grade_score(score),
    }


def _confidence(measured_count, vertebra_count, truncated_count):
    """Measurement quality reflecting vertebra line support and disc coverage."""
    base = 0.85 if (measured_count >= 4 and vertebra_count >= 4) else 0.70
    if truncated_count:
        base -= min(0.20, 0.08 * truncated_count)
    return round(max(0.45, min(0.95, base)), 2)


def _draw_overlay(image, line_params, anchors, records, truncated_discs, worst_severity, output_path, facing="left", p_hd=None):
    """Render posterior vertebral reference line, disc contours, protrusion ticks, and labels."""
    overlay = image.copy()
    scale = io.scale_for(overlay)
    line_thickness = max(int(round(2.5 * scale)), 1)
    dot_radius = max(int(round(5 * scale)), 2)

    if line_params is not None and anchors is not None and len(anchors) >= 2:
        slope, intercept = line_params
        ys = [float(anchors[:, 1].min()), float(anchors[:, 1].max())] + [float(r["center"][1]) for r in records]
        y_min = max(0, int(min(ys) - 25 * scale))
        y_max = min(image.shape[0] - 1, int(max(ys) + 25 * scale))
        x1 = int(round(slope * y_min + intercept))
        x2 = int(round(slope * y_max + intercept))
        cv2.line(overlay, (x1, y_min), (x2, y_max), COLORS["reference"], max(int(round(2 * scale)), 1), cv2.LINE_AA)
        for pt in anchors:
            cv2.circle(overlay, tuple(pt.astype(int)), max(dot_radius - 1, 2), COLORS["reference"], -1, cv2.LINE_AA)

    for disc in truncated_discs:
        pts = disc["points"].astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(overlay, [pts], True, COLORS["skipped"], max(line_thickness - 1, 1), cv2.LINE_AA)

    status_tags = {"normal": "normal", "moderate": "suspicious", "severe": "herniation"}
    for rec in records:
        color = COLORS[rec["severity"]]
        pts = rec["points"].astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(overlay, [pts], True, color, line_thickness, cv2.LINE_AA)

        cy = int(round(rec["center"][1]))
        cv2.circle(overlay, (int(round(rec["center"][0])), cy), dot_radius, color, -1, cv2.LINE_AA)
        if rec["protrusionPx"] > 0:
            cv2.line(
                overlay,
                (int(round(rec["ref_x"])), cy),
                (int(round(rec["post_x"])), cy),
                color,
                max(line_thickness, 2),
                cv2.LINE_AA,
            )

        tag = status_tags.get(rec["severity"], rec["severity"])
        text = f"{rec['level']}: {rec['score']:.2f} ({tag})"
        if facing == "left":
            label_x = max(rec["post_x"], rec["ref_x"]) + 12 * scale
        else:
            label_x = max(4.0, min(rec["post_x"], rec["ref_x"]) - 165 * scale)
        io.draw_label(overlay, text, (label_x, rec["center"][1] + 4 * scale), color, scale)

    max_score = max((r["score"] for r in records), default=0.0)
    title = (
        f"Herniated Disc | p={p_hd:.2f} ({worst_severity})"
        if p_hd is not None else f"Herniated Disc | max {max_score:.2f} ({worst_severity})"
    )
    io.draw_title(overlay, title, scale)
    io.save_overlay(overlay, output_path)


def _summarize(records, max_score, worst_severity, truncated_labels, abnormal_levels, p_hd=None, facing="left"):
    """Concise calibrated clinical summary string."""
    prob_part = f" (ensemble p={p_hd:.2f}, {facing}-facing)" if p_hd is not None else f" ({facing}-facing)"
    parts = [
        f"Evaluated {len(records)} measurable lumbar disc contour(s) alongside L1-S1 posterior corridor radiomics{prob_part}."
    ]
    if worst_severity != "normal" and abnormal_levels:
        parts.append(
            f"Posterior disc protrusion / focal contour herniation flagged involving {', '.join(abnormal_levels)}; "
            f"overall grade is {worst_severity} (peak contour score {max_score:.2f})."
        )
    else:
        parts.append(
            f"No significant posterior disc herniation detected (peak contour score {max_score:.2f})."
        )
    if truncated_labels:
        parts.append(f"Border-clipped contour(s): {', '.join(truncated_labels)}.")
    return " ".join(parts)


def main(prob_override=None):
    parser = io.build_parser("Screen for lumbar disc herniation from posterior disc protrusion and curvature")
    args = parser.parse_args()

    try:
        image = io.load_image(args.image)
    except FileNotFoundError as exc:
        io.fail(CONDITION, args, str(exc))

    vert_mask = io.resolve_mask(args, prefer="inner")
    vertebrae = io.load_vertebrae(vert_mask, image.shape) if vert_mask and os.path.exists(vert_mask) else []
    if len(vertebrae) < MIN_VERTEBRAE:
        io.fail(
            CONDITION,
            args,
            f"Need at least {MIN_VERTEBRAE} lumbar vertebrae to fit the posterior reference line; found {len(vertebrae)}.",
        )

    facing = io.detect_facing(image, vertebrae)
    disc_mask = io.resolve_mask(args, prefer="disc")
    discs = io.load_discs(disc_mask, image.shape, explicit=bool(args.mask_disc)) if disc_mask and os.path.exists(disc_mask) else []

    line_params, anchors = _posterior_line(vertebrae, facing=facing)
    if line_params is None:
        io.fail(CONDITION, args, "Could not fit posterior vertebral margin line from available contours.")

    measured = []
    unreliable = []
    for disc in discs:
        if disc["truncated"]:
            unreliable.append(disc)
            continue
        rec = _measure_disc(disc, line_params, facing=facing)
        if rec is None:
            unreliable.append(disc)
            continue
        measured.append(rec)

    ml_res = mm.predict_disc_condition(image, vertebrae, discs, CONDITION, facing=facing)
    if ml_res is None and not measured:
        io.fail(
            CONDITION,
            args,
            "No intact intervertebral discs or usable vertebral pair corridors remain for evaluation.",
        )

    max_score = max((r["score"] for r in measured), default=0.0)
    max_protrusion_px = max((r["protrusionPx"] for r in measured), default=0.0)
    truncated_labels = [d["label"] for d in unreliable]

    if ml_res is not None:
        model_thresh = float(ml_res["threshold"])
        p_hd = float(prob_override) if prob_override is not None else float(ml_res["prob"])
        bundle = ml_res["bundle"]
        level_meta = bundle["level_meta"]
        lvl_probs = ml_res["level_probs"]
        per_level_opt = [
            {**m, "prob": round(float(lp), 4)}
            for m, lp in zip(level_meta, lvl_probs)
        ]

        is_abnormal = p_hd >= model_thresh
        if not is_abnormal:
            worst_severity = "normal"
            for rec in measured:
                rec["severity"] = "normal"
            abnormal_levels = []
        else:
            worst_severity = "severe" if (p_hd >= model_thresh + 0.22 or max_score > SUSPICIOUS_MAX_SCORE) else "moderate"
            for idx_r, rec in enumerate(measured):
                lp = lvl_probs[idx_r] if idx_r < len(lvl_probs) else p_hd
                is_lvl_abn = (rec["score"] > NORMAL_MAX_SCORE or rec["protrusionRatio"] > 0.08 or lp >= 0.45)
                rec["severity"] = worst_severity if is_lvl_abn else "normal"
            flagged_opt = [
                m["level"]
                for m, lp in zip(level_meta, lvl_probs)
                if m["postProtrusion"] >= 0.08 or lp >= 0.45
            ]
            flagged_mask = [r["level"] for r in measured if r["severity"] != "normal"]
            abnormal_levels = list(dict.fromkeys(flagged_mask + flagged_opt))
            if not abnormal_levels and level_meta:
                top_opt = max(zip(level_meta, lvl_probs), key=lambda x: (x[1], x[0]["postProtrusion"]))[0]
                abnormal_levels = [top_opt["level"]]
    else:
        model_thresh = None
        p_hd = None
        per_level_opt = []
        worst_severity = io.worst([r["severity"] for r in measured])
        abnormal_levels = [r["level"] for r in measured if r["severity"] != "normal"]

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    _draw_overlay(image, line_params, anchors, measured, unreliable, worst_severity, args.output, facing=facing, p_hd=p_hd)

    per_level = [
        {
            "level": r["level"],
            "protrusionPx": r["protrusionPx"],
            "protrusionRatio": r["protrusionRatio"],
            "curvature": r["curvature"],
            "score": r["score"],
            "severity": r["severity"],
        }
        for r in measured
    ]

    caveats = list(CAVEATS)
    if p_hd is not None:
        caveats.append(
            f"Calibrated bilateral ensemble (p={p_hd:.2f}, threshold={model_thresh:.2f}, {facing}-facing) combines posterior canal/corridor ConvNets, segmental wedging, cortical Z-scores, and SoftArgmax retrolisthesis."
        )

    io.emit({
        "condition": CONDITION,
        "measurable": True,
        "severity": worst_severity,
        "confidence": _confidence(max(len(measured), len(per_level_opt)), len(vertebrae), len(unreliable)),
        "imagePath": os.path.abspath(args.output),
        "metrics": {
            "maxScore": max_score,
            "maxProtrusionPx": max_protrusion_px,
            "discCount": len(measured),
            "abnormalLevels": abnormal_levels,
            "unreliableLevels": truncated_labels,
            "perLevel": per_level,
            "ensembleProbability": round(p_hd, 4) if p_hd is not None else None,
            "modelThreshold": round(model_thresh, 4) if model_thresh is not None else None,
            "detectedFacing": facing,
            "perLevelOptical": per_level_opt,
        },
        "summary": _summarize(measured, max_score, worst_severity, truncated_labels, abnormal_levels, p_hd=p_hd, facing=facing),
        "caveats": caveats,
    })


if __name__ == "__main__":
    main()
