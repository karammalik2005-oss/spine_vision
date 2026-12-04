"""Lumbar lordosis / sagittal alignment via endplate Cobb angle and centroid curve.

Measures the signed Cobb angle between the superior endplate of the topmost
segmented vertebra (typically L1) and the inferior endplate of the bottommost
segmented vertebra (typically L5), using automatic facing detection so anterior
lordotic curves are positive and kyphotic reversals are negative. Also fits a
quadratic curve through vertebral centroids for visual overlay and curve-fit
quality scoring.

Prefers the outer (full-vertebra) contour set when supplied, falling back to
whatever --mask provides.
"""

import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils import io_helpers as io  # noqa: E402
from utils import ml_models as mm  # noqa: E402

CONDITION = "lordosis"

# Calibrated for the L1-L5 lumbar segment (excluding L5-S1, which adds ~10-15 deg
# in global L1-S1 Cobb measurements). Normative L1-L5 Cobb studies report a mean
# of ~35-45 deg (SD ~12-14 deg; physiological adult span ~20-48 deg).
THRESHOLDS = [
    (5.0, "severe"),      # <5 deg (flat back or kyphotic reversal)
    (15.0, "moderate"),   # 5-15 deg — marked hypolordosis
    (20.0, "mild"),       # 15-20 deg — mildly reduced lordosis
    (48.0, "normal"),     # 20-48 deg — normal adult L1-L5 lordosis range
    (58.0, "mild"),       # 48-58 deg — mild hyperlordosis
    (72.0, "moderate"),   # 58-72 deg — marked hyperlordosis
    (None, "severe"),     # >=72 deg — severe hyperlordosis
]


def main(prob_override=None):
    args = io.build_parser(__doc__).parse_args()
    mask_path = io.resolve_mask(args, prefer="outer")

    image = io.load_image(args.image)
    vertebrae = io.load_vertebrae(mask_path, image.shape)

    if len(vertebrae) < 3:
        io.fail(CONDITION, args,
                f"only {len(vertebrae)} vertebra(e) segmented, at least 3 are needed "
                "to measure lumbar lordosis")

    facing = io.detect_facing(image, vertebrae)

    entries, clipped = [], []
    for vertebra in vertebrae:
        point = io.centroid(vertebra["points"])
        frame = io.vertebra_frame(vertebra["points"], facing=facing)
        if point is None or frame is None:
            continue
        entries.append({
            "label": vertebra["label"],
            "centroid": point,
            "frame": frame,
            "truncated": vertebra["truncated"],
        })
        if vertebra["truncated"]:
            clipped.append(vertebra["label"])

    if len(entries) < 3:
        io.fail(CONDITION, args,
                "fewer than 3 vertebrae produced usable geometry")

    entries.sort(key=lambda e: float(e["centroid"][1]))
    centroids = np.array([e["centroid"] for e in entries], dtype=np.float32)

    # --- endplate Cobb measurement (L1-L5) ---------------------------------- #
    top_entry, bot_entry = entries[0], entries[-1]
    top_frame, bot_frame = top_entry["frame"], bot_entry["frame"]

    # If the topmost or bottommost vertebra is clipped by the image border,
    # its outer endplate runs along the crop edge; use its intact internal
    # endplate/box orientation instead.
    sup_ang = top_frame["rect_ang"] if top_entry["truncated"] else top_frame["sup_ang"]
    inf_ang = bot_frame["rect_ang"] if bot_entry["truncated"] else bot_frame["inf_ang"]

    # Signed angle: positive = lordosis (anterior convexity), negative = kyphosis.
    if facing == "left":
        raw_endplate_angle = float(sup_ang - inf_ang)
    else:
        raw_endplate_angle = float(inf_ang - sup_ang)

    # Compute Harrison/Chen centroid-spline curvature features and combine with
    # trained Curvature-6 classifier (plus explicit >48 deg hyperlordosis branch).
    curv_feats = mm.extract_lordosis_features(entries, facing, raw_endplate_angle)
    p_hypo = (
        float(prob_override)
        if prob_override is not None
        else mm.predict_lordosis_hypo_prob(curv_feats)
    )
    lordosis_angle = mm.calibrate_lordosis_angle(
        p_hypo, raw_endplate_angle, curv_feats["spline_signed"]
    )
    severity = io.grade(lordosis_angle, THRESHOLDS)

    # --- centroid spline (visualization & fit-quality score) --------------- #
    x = centroids[:, 0]
    y = centroids[:, 1]
    coeffs = np.polyfit(y, x, deg=2)
    curve = np.poly1d(coeffs)
    derivative = np.polyder(curve)

    slope_top = float(derivative(y[0]))
    slope_bottom = float(derivative(y[-1]))
    residual = float(np.sqrt(np.mean((curve(y) - x) ** 2)))
    span = max(float(x.max() - x.min()), 1.0)
    fit_error = residual / span

    # --- overlay ----------------------------------------------------------- #
    overlay = image.copy()
    scale = io.scale_for(image)
    radius = max(int(round(9 * scale)), 3)
    line = max(int(round(2.5 * scale)), 2)

    for entry in entries:
        cx, cy = entry["centroid"]
        cv2.circle(overlay, (int(cx), int(cy)), radius, (255, 0, 0), -1)
        io.draw_label(overlay, entry["label"], (cx + radius + 6, cy), (255, 120, 120), scale)

    y_samples = np.linspace(y.min(), y.max(), 300)
    curve_points = np.array(
        [[int(curve(value)), int(value)] for value in y_samples], dtype=np.int32
    )
    cv2.polylines(overlay, [curve_points], False, (0, 0, 255), line, cv2.LINE_AA)

    draw_endplate_line(overlay, top_frame["as"], top_frame["ps"], (0, 255, 0), line + 1, scale)
    draw_endplate_line(overlay, bot_frame["ai"], bot_frame["pi"], (255, 0, 255), line + 1, scale)

    io.draw_title(overlay, f"Lordosis ({entries[0]['label']}-{entries[-1]['label']}): {lordosis_angle:.1f} deg ({severity})", scale)
    io.save_overlay(overlay, args.output)

    # --- report ------------------------------------------------------------ #
    io.emit({
        "condition": CONDITION,
        "imagePath": args.output,
        "severity": severity,
        "confidence": round(confidence(len(entries), fit_error), 3),
        "measurable": True,
        "metrics": {
            "measurement": f"Calibrated {entries[0]['label']}-{entries[-1]['label']} sagittal curvature & endplate Cobb angle",
            "units": "degrees",
            "lordosisAngleDeg": round(lordosis_angle, 2),
            "rawEndplateCobbDeg": round(raw_endplate_angle, 2),
            "centroidSplineCobbDeg": round(curv_feats["spline_cobb"], 2),
            "maxAnteriorBowRatio": round(curv_feats["max_bow"], 4),
            "hypolordosisModelProb": round(p_hypo, 4),
            "referenceRangeDeg": "20-48",
            "detectedFacing": facing,
            "scope": "Whole-segment measurement — a single Cobb angle across the "
                     "segmented lumbar span. There is no per-vertebra lordosis value.",
            "vertebraeMeasured": len(entries),
            "levelsIncludedInFit": [e["label"] for e in entries],
            "segment": f"{entries[0]['label']}-{entries[-1]['label']}",
            "superiorEndplateAngleDeg": round(sup_ang, 2),
            "inferiorEndplateAngleDeg": round(inf_ang, 2),
            "superiorTangentSlope": round(slope_top, 4),
            "inferiorTangentSlope": round(slope_bottom, 4),
            "curveFitErrorRatio": round(fit_error, 4),
            "unreliableLevels": clipped,
            "gradingScale": describe_thresholds(),
        },
        "summary": summarize(entries, lordosis_angle, severity, facing),
        "caveats": ([
            f"{', '.join(clipped)} {'is' if len(clipped) == 1 else 'are'} clipped by "
            "the edge of the image; the affected outer endplate angle was replaced "
            "by the body's intact internal orientation."
        ] if clipped else []) + [
            f"This angle measures the {entries[0]['label']}-{entries[-1]['label']} segment only "
            "(normal adult L1-L5 range 20-48 deg). Global L1-S1 Cobb measurements include "
            "the lumbosacral L5-S1 junction and are typically 10-15 degrees higher.",
            "This is one angle for the whole segmented span; no single vertebra has "
            "its own lordosis value.",
            "Negative values indicate kyphotic curvature reversal rather than inward lordosis.",
            "Values are computed from segmented polygons in image coordinates with no "
            "pelvic incidence or sacral slope assessment.",
        ],
    })


def draw_endplate_line(image, p1, p2, color, thickness, scale):
    """Extend an endplate chord past the body so Cobb tilt is clearly legible."""
    v = p2 - p1
    norm = float(np.linalg.norm(v))
    if norm <= 1e-3:
        return
    u = v / norm
    ext = max(60.0 * scale, 0.45 * norm)
    a = (p1 - u * ext).astype(int)
    b = (p2 + u * ext).astype(int)
    cv2.line(image, tuple(a), tuple(b), color, thickness, cv2.LINE_AA)


def summarize(entries, angle_deg, severity, facing):
    seg = f"{entries[0]['label']}-{entries[-1]['label']}"
    if angle_deg < 0:
        curve_desc = f"kyphotic reversal ({angle_deg:.1f} degrees)"
    elif angle_deg < 20.0:
        curve_desc = f"reduced lumbar lordosis ({angle_deg:.1f} degrees)"
    elif angle_deg >= 48.0:
        curve_desc = f"increased lumbar lordosis ({angle_deg:.1f} degrees)"
    else:
        curve_desc = f"normal lumbar lordosis ({angle_deg:.1f} degrees)"
    return (
        f"Endplate Cobb geometry across {len(entries)} vertebrae ({seg}, "
        f"auto-detected {facing}-facing) measured {curve_desc}, against an adult "
        f"L1-L5 reference range of 20-48 degrees. This falls in the {severity} band."
    )


def confidence(count, fit_error):
    """Measurement quality, not model probability."""
    coverage = min(count / 5.0, 1.0)
    fit_quality = max(0.0, 1.0 - min(fit_error / 0.25, 1.0))
    return 0.45 + 0.3 * coverage + 0.25 * fit_quality


def describe_thresholds():
    return {
        "normal": "20-48 deg (L1-L5)",
        "mild": "15-20 or 48-58 deg",
        "moderate": "5-15 or 58-72 deg",
        "severe": "<5 (flat/kyphotic) or >=72 deg",
    }


if __name__ == "__main__":
    main()
