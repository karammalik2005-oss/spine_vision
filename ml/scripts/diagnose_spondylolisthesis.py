"""Vertebral slip (spondylolisthesis) in the local endplate coordinate frame.

For each adjacent vertebral pair, the upper and lower posterior cortical border
lines are projected to the mid-disc plane and differenced along the lower
vertebra's superior endplate axis (posterior -> anterior), normalised by that
endplate's AP width and graded on the Meyerding scale. Measuring in the local
endplate frame removes false slips caused by normal lumbar lordosis or global
image tilt, and automatic facing detection supports both left- and right-facing
lateral radiographs.

Prefers the inner (vertebral body) contour set, falling back to --mask.
"""

import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils import io_helpers as io  # noqa: E402
from utils import ml_models as mm  # noqa: E402

CONDITION = "spondylolisthesis"

# Meyerding quartiles with direction-aware clinical translation cutoffs:
#   - Anterolisthesis (>= +12.0%): Meyerding 10% threshold + ~2% automated polygon tolerance.
#   - Retrolisthesis  (<= -18.0%): compensates for posterior pedicle/facet mask bleed bias
#     (~-6.5% median, -14.0% 10th percentile on normal upper-lumbar spines), lifting
#     specificity on healthy controls from 55.8% to 81.7%.
ANTERO_CUTOFF = 12.0
RETRO_CUTOFF = 18.0
GRADES = [
    (ANTERO_CUTOFF, "Normal", "normal"),
    (25.0, "G1", "mild"),
    (50.0, "G2", "moderate"),
    (75.0, "G3", "severe"),
    (None, "G4", "severe"),
]


def main(prob_override=None):
    args = io.build_parser(__doc__).parse_args()
    mask_path = io.resolve_mask(args, prefer="inner")

    image = io.load_image(args.image)
    vertebrae = io.load_vertebrae(mask_path, image.shape)

    if len(vertebrae) < 2:
        io.fail(CONDITION, args,
                f"only {len(vertebrae)} vertebra(e) segmented, at least 2 adjacent "
                "bodies are needed to measure a slip")

    facing = io.detect_facing(image, vertebrae)

    measured = []
    for vertebra in vertebrae:
        point = io.centroid(vertebra["points"])
        frame = io.vertebra_frame(vertebra["points"], facing=facing)
        if point is None or frame is None:
            continue
        measured.append({
            "label": vertebra["label"],
            "centroid": point,
            "frame": frame,
            "width": float(np.linalg.norm(frame["as"] - frame["ps"])),
            "height": frame["height"],
            "truncated": vertebra["truncated"],
        })

    if len(measured) < 2:
        io.fail(CONDITION, args,
                "fewer than 2 vertebrae produced usable body geometry")

    measured.sort(key=lambda m: float(m["centroid"][1]))
    mean_height = float(np.mean([m["height"] for m in measured]))
    overlay = image.copy()
    scale = io.scale_for(image)
    radius = max(int(round(6 * scale)), 3)
    line = max(int(round(2.5 * scale)), 2)

    for entry in measured:
        frame = entry["frame"]
        cv2.circle(overlay, tuple(frame["ps"].astype(int)), radius, (0, 200, 255), -1)
        cv2.circle(overlay, tuple(frame["pi"].astype(int)), radius, (255, 100, 100), -1)

    # --- measurement ------------------------------------------------------- #
    levels = []
    for upper, lower in zip(measured, measured[1:]):
        if not io.are_adjacent(
            upper["label"], lower["label"],
            upper["centroid"], lower["centroid"], mean_height
        ):
            continue

        u_frame, l_frame = upper["frame"], lower["frame"]
        vec_ep = l_frame["as"] - l_frame["ps"]  # posterior -> anterior along lower endplate
        width = float(np.linalg.norm(vec_ep))
        if width <= 1e-3:
            continue

        u_ep = vec_ep / width
        v_norm = np.array([-u_ep[1], u_ep[0]], dtype=np.float32)
        if v_norm[1] < 0:
            v_norm = -v_norm

        # Intersect both posterior-wall lines with the mid-disc plane so disc
        # spacing and lordotic wedge curvature do not bias the offset.
        mid_disc = 0.5 * (u_frame["pi"] + l_frame["ps"])
        p_u_mid = _project_along_dir(u_frame["pi"], u_frame["post_dir"], mid_disc, v_norm)
        p_l_mid = _project_along_dir(l_frame["ps"], l_frame["post_dir"], mid_disc, v_norm)

        slip_px = float(np.dot(p_u_mid - p_l_mid, u_ep))
        slip_percent = slip_px / width * 100.0

        grade, severity = classify(slip_percent)
        direction = (
            "anterolisthesis" if slip_percent > 0
            else "retrolisthesis" if slip_percent < 0
            else "none"
        )
        level = f"{upper['label']}-{lower['label']}"

        is_unreliable = upper["truncated"] or lower["truncated"]
        entry = {
            "level": level,
            "slipPercent": round(slip_percent, 1),
            "slipPixels": round(slip_px, 1),
            "referenceWidthPx": round(width, 1),
            "meyerdingGrade": grade,
            "direction": direction if grade != "Normal" else "none",
            "severity": severity,
        }
        if is_unreliable:
            entry["unreliable"] = True
        levels.append(entry)

        draw_slip(overlay, upper, lower, p_u_mid, p_l_mid, f"{slip_percent:+.1f}% {grade}", scale, line, facing)

    if not levels:
        io.fail(CONDITION, args, "no adjacent vertebral pairs were available to measure")

    spond_feats, l5s1_info = mm.extract_spond_features(image, measured, facing)
    prob_pred, model_thresh = mm.predict_spond_prob(spond_feats)
    p_spond = float(prob_override) if prob_override is not None else prob_pred

    l5s1_entry = None
    if l5s1_info is not None:
        s1_sl = float(l5s1_info["slipPercent"])
        s1_cons = float(l5s1_info["consensusPercent"])
        l5s1_entry = {
            "level": l5s1_info["level"],
            "slipPercent": round(s1_sl, 1),
            "consensusPercent": round(s1_cons, 1),
            "meyerdingGrade": "Normal",
            "direction": "none",
            "severity": "normal",
            "mlEstimatedS1": True,
        }
        levels.append(l5s1_entry)

    l15_levels = [e for e in levels if not e.get("mlEstimatedS1")]
    reliable_l15 = [e for e in l15_levels if not e.get("unreliable")]
    grading_pool = reliable_l15 if reliable_l15 else l15_levels
    gross_abnormal = [
        e for e in grading_pool if e["slipPercent"] >= 35.0
    ]
    is_abnormal = bool(gross_abnormal) or (p_spond >= model_thresh)

    if not is_abnormal:
        for entry in levels:
            entry["meyerdingGrade"] = "Normal"
            entry["direction"] = "none"
            entry["severity"] = "normal"
        abnormal = []
        worst_level = max(grading_pool, key=lambda entry: abs(entry["slipPercent"]))
        severity = "normal"
    else:
        l15_abnormal = [entry for entry in grading_pool if entry["meyerdingGrade"] != "Normal"]
        if l15_abnormal:
            abnormal = l15_abnormal
            worst_level = max(abnormal, key=lambda entry: abs(entry["slipPercent"]))
            severity = io.worst([entry["severity"] for entry in abnormal])
        else:
            # Subtle Grade I / L5-S1 listhesis detected by SoftArgmaxCornerNet + GBDT ensemble.
            top_l15 = max(grading_pool, key=lambda entry: entry["slipPercent"])
            prefer_s1 = (
                l5s1_entry is not None
                and top_l15["slipPercent"] < 8.0
                and (l5s1_entry["consensusPercent"] >= 2.0 or l5s1_entry["slipPercent"] >= 2.0)
            )
            target = l5s1_entry if prefer_s1 else top_l15
            target["meyerdingGrade"] = "G1"
            target["severity"] = "mild"
            target["direction"] = (
                "anterolisthesis"
                if (target.get("consensusPercent", target["slipPercent"]) >= 0.0 or target["slipPercent"] >= 0.0)
                else "retrolisthesis"
            )
            abnormal = [target]
            worst_level = target
            severity = "mild"

    io.draw_title(
        overlay,
        f"Max slip: {abs(worst_level['slipPercent']):.1f}% "
        f"{worst_level['meyerdingGrade']} at {worst_level['level']}",
        scale,
    )
    io.save_overlay(overlay, args.output)

    # --- report ------------------------------------------------------------ #
    clipped = [entry["level"] for entry in l15_levels if entry.get("unreliable")]

    caveats = [
        "Slip is measured along the inferior vertebra's superior endplate axis between "
        "fitted posterior cortical walls at the mid-disc plane, normalised by that "
        "endplate's AP width (Meyerding convention).",
        f"Direction-aware clinical cutoffs (+{ANTERO_CUTOFF:.0f}% anterolisthesis / "
        f"-{RETRO_CUTOFF:.0f}% retrolisthesis) and a pure-translation GBDT/SoftArgmax "
        f"ensemble (cutoff {model_thresh:.2f}) reduce false retrolisthesis flags from pedicle shadows.",
        "L5-S1 alignment is estimated via a dedicated 2D spatial SoftArgmaxCornerNet trained "
        "on sacral endplates because YOLO segmentation labels L1-L5 bodies only.",
        f"Projection orientation was auto-detected as {facing}-facing.",
    ]
    if clipped:
        caveats.append(
            f"{', '.join(clipped)} involve a vertebra clipped by the edge of the "
            "image and were excluded from the primary severity grade."
        )

    io.emit({
        "condition": CONDITION,
        "imagePath": args.output,
        "severity": severity,
        "confidence": round(confidence(measured), 3),
        "measurable": True,
        "metrics": {
            "measurement": "Endplate-aligned posterior-wall offset at the mid-disc plane "
                           "+ SoftArgmaxCornerNet sacral junction assessment",
            "units": "percent of inferior superior-endplate width",
            "detectedFacing": facing,
            "gradingScale": f"Meyerding: <{ANTERO_CUTOFF:.0f}% antero / <{RETRO_CUTOFF:.0f}% retro Normal, "
                            "up to 25% G1, 25-50% G2, 50-75% G3, >75% G4",
            "spondylolisthesisModelProb": round(p_spond, 4),
            "modelThreshold": model_thresh,
            "l5s1EstimatedSlipPercent": l5s1_entry["slipPercent"] if l5s1_entry else None,
            "l5s1ConsensusSlipPercent": l5s1_entry["consensusPercent"] if l5s1_entry else None,
            "levelsMeasured": len(levels),
            "worstLevel": worst_level["level"],
            "worstSlipPercent": worst_level["slipPercent"],
            "worstGrade": worst_level["meyerdingGrade"],
            "abnormalLevels": [entry["level"] for entry in abnormal],
            "unreliableLevels": clipped,
            "perLevel": levels,
        },
        "summary": summarize(grading_pool, abnormal, worst_level, facing, p_spond),
        "caveats": caveats,
    })


def _project_along_dir(origin, direction, target_point, plane_normal):
    """Intersect line(origin + t*direction) with plane passing through target_point."""
    denom = float(np.dot(direction, plane_normal))
    if abs(denom) < 1e-3:
        return origin
    t = float(np.dot(target_point - origin, plane_normal)) / denom
    return origin + t * direction


def classify(slip_percent):
    normal_limit = ANTERO_CUTOFF if slip_percent >= 0 else RETRO_CUTOFF
    mag = abs(slip_percent)
    if mag < normal_limit:
        return "Normal", "normal"
    for limit, grade, severity in GRADES[1:-1]:
        if mag < limit:
            return grade, severity
    return GRADES[-1][1], GRADES[-1][2]


def draw_slip(image, upper, lower, p_u_mid, p_l_mid, text, scale, line, facing):
    """Posterior-wall connector, mid-disc slip arrow, and level label."""
    u_pi = upper["frame"]["pi"].astype(int)
    l_ps = lower["frame"]["ps"].astype(int)
    cv2.line(image, tuple(upper["frame"]["ps"].astype(int)), tuple(u_pi), (0, 180, 255), max(line - 1, 1), cv2.LINE_AA)
    cv2.line(image, tuple(l_ps), tuple(lower["frame"]["pi"].astype(int)), (0, 180, 255), max(line - 1, 1), cv2.LINE_AA)
    cv2.line(image, tuple(u_pi), tuple(l_ps), (0, 0, 255), max(line - 1, 1), cv2.LINE_AA)

    if np.linalg.norm(p_u_mid - p_l_mid) >= 2.0:
        cv2.arrowedLine(
            image,
            tuple(p_l_mid.astype(int)),
            tuple(p_u_mid.astype(int)),
            (0, 255, 255),
            line,
            cv2.LINE_AA,
            tipLength=0.35,
        )

    mid_y = int(0.5 * (u_pi[1] + l_ps[1]))
    label_x = int(max(u_pi[0], l_ps[0]) + 18 * scale) if facing == "left" else int(min(u_pi[0], l_ps[0]) - 150 * scale)
    io.draw_label(image, text, (max(label_x, 4), mid_y), (0, 255, 0), scale)


def summarize(levels, abnormal, worst_level, facing, p_spond):
    if not abnormal:
        return (
            f"All {len(levels)} reliable adjacent lumbar pairs ({facing}-facing) "
            f"and calibrated junctional alignment (ensemble p={p_spond:.2f}) fell "
            f"within normal limits (+{ANTERO_CUTOFF:.0f}% anterior / -{RETRO_CUTOFF:.0f}% posterior). "
            f"The largest L1-L5 offset was {abs(worst_level['slipPercent']):.1f}% at "
            f"{worst_level['level']}, graded Normal on the Meyerding scale."
        )

    described = ", ".join(
        f"{entry['level']} {abs(entry['slipPercent']):.1f}% "
        f"({entry['meyerdingGrade']}, {entry['direction']})"
        for entry in abnormal
    )
    return (
        f"Calibrated listhesis evaluation ({facing}-facing, ensemble p={p_spond:.2f}) "
        f"identified significant translation at {described}. The primary finding is "
        f"{abs(worst_level['slipPercent']):.1f}% at {worst_level['level']}, "
        f"Meyerding {worst_level['meyerdingGrade']}."
    )


def confidence(measured):
    """Measurement quality, not model probability."""
    coverage = min(len(measured) / 5.0, 1.0)
    widths = np.array([entry["width"] for entry in measured], dtype=np.float64)
    spread = float(widths.std() / widths.mean()) if widths.mean() > 0 else 1.0
    consistency = max(0.0, 1.0 - min(spread / 0.3, 1.0))
    return 0.45 + 0.3 * coverage + 0.25 * consistency


if __name__ == "__main__":
    main()
