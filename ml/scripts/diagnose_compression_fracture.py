"""Vertebral compression fracture via Genant semiquantitative height ratios.

For each unclipped vertebral body, perpendicular anterior (Ha), middle (Hm), and
posterior (Hp) column heights are measured in the vertebra's endplate-aligned
frame (with automatic left/right facing detection). Each body is graded against
Genant's (1993) 20% / 25% / 40% height-loss cutoffs using intra-vertebral
wedging/biconcavity (Ha/Hp, Hm/Hp) and Eastell (1991) column-matched adjacent
height references (Ha/adj_Ha, Hm/adj_Hm, Hp/adj_Hp, plus Ha/adj_Hp & Hm/adj_Hp
at L1-L4) so wedge, biconcave, and uniform crush fractures are detected while
physiological trapezoidal narrowing of L5 over the sacrum is not misread.

Prefers the inner (vertebral body) contour set, falling back to --mask.
"""

import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils import io_helpers as io  # noqa: E402

CONDITION = "compression_fracture"

# Genant (1993) Semiquantitative height reduction thresholds:
#   Grade 0 (Normal):   <20% loss  (ratio >= 0.80)
#   Grade 1 (Mild):     20-25% loss (0.75 <= ratio < 0.80)
#   Grade 2 (Moderate): 25-40% loss (0.60 <= ratio < 0.75)
#   Grade 3 (Severe):   >40% loss  (ratio < 0.60)
BANDS = [
    (0.80, "Normal", "normal", (0, 255, 0)),
    (0.75, "Mild", "mild", (255, 255, 0)),
    (0.60, "Fracture", "moderate", (255, 140, 0)),
    (None, "Fracture", "severe", (255, 0, 0)),
]

PLAUSIBLE_RATIO = (0.35, 1.60)


def main():
    args = io.build_parser(__doc__).parse_args()
    mask_path = io.resolve_mask(args, prefer="inner")

    image = io.load_image(args.image)
    vertebrae = io.load_vertebrae(mask_path, image.shape)

    if not vertebrae:
        io.fail(CONDITION, args, "no vertebrae found in the segmentation mask")

    facing = io.detect_facing(image, vertebrae)

    overlay = image.copy()
    scale = io.scale_for(image)
    radius = max(int(round(6 * scale)), 3)
    line = max(int(round(2.5 * scale)), 2)

    valid, unmeasurable = [], []
    for vertebra in vertebrae:
        label = vertebra["label"]
        centre = io.centroid(vertebra["points"])
        if centre is None:
            unmeasurable.append(label)
            continue
        if vertebra["truncated"]:
            unmeasurable.append(label)
            io.draw_label(overlay, f"{label} clipped", centre + np.array([15, 0]),
                          (180, 180, 180), scale)
            continue

        frame = io.vertebra_frame(vertebra["points"], facing=facing)
        if frame is None or frame["hp"] <= 0 or frame["ha"] <= 0:
            unmeasurable.append(label)
            io.draw_label(overlay, f"{label} n/a", centre + np.array([15, 0]),
                          (180, 180, 180), scale)
            continue

        ap_ratio = frame["ha"] / frame["hp"]
        if not PLAUSIBLE_RATIO[0] <= ap_ratio <= PLAUSIBLE_RATIO[1]:
            unmeasurable.append(label)
            io.draw_label(overlay, f"{label} n/a", centre + np.array([15, 0]),
                          (180, 180, 180), scale)
            continue

        valid.append({"label": label, "centre": centre, "frame": frame})

    if not valid:
        io.fail(CONDITION, args,
                "no unclipped vertebra produced a usable anterior/posterior height pair")

    levels, raw_ratios = [], {}
    has = [v["frame"]["ha"] for v in valid]
    hms = [v["frame"]["hm"] for v in valid]
    hps = [v["frame"]["hp"] for v in valid]

    for idx, item in enumerate(valid):
        label = item["label"]
        centre = item["centre"]
        frame = item["frame"]

        adj_a = [has[j] for j in range(len(valid)) if abs(j - idx) == 1]
        adj_m = [hms[j] for j in range(len(valid)) if abs(j - idx) == 1]
        adj_p = [hps[j] for j in range(len(valid)) if abs(j - idx) == 1]
        ref_a = float(np.mean(adj_a)) if adj_a else frame["ha"]
        ref_m = float(np.mean(adj_m)) if adj_m else frame["hm"]
        ref_p = float(np.mean(adj_p)) if adj_p else frame["hp"]

        r_ap = frame["ha"] / frame["hp"]
        r_mp = frame["hm"] / frame["hp"]
        r_col_a = frame["ha"] / ref_a
        r_col_m = frame["hm"] / ref_m
        r_col_p = frame["hp"] / ref_p

        # Cross-compare anterior/middle to adjacent posterior height at L1-L4 so subtle
        # wedge loss with mild posterior scalloping is caught; skip at L5 where normal
        # lumbosacral trapezoidal wedging would falsely trigger against L4 Hp.
        candidates = [r_ap, r_mp, r_col_a, r_col_m, r_col_p]
        if label != "L5":
            candidates.extend([frame["ha"] / ref_p, frame["hm"] / ref_p])

        eff_ratio = float(min(candidates))
        status, severity, color = classify(eff_ratio)
        height_loss = max(0.0, (1.0 - eff_ratio) * 100.0)

        morph = "none"
        if status != "Normal":
            ant_min = min(r_ap, r_col_a, frame["ha"] / ref_p if label != "L5" else r_col_a)
            mid_min = min(r_mp, r_col_m, frame["hm"] / ref_p if label != "L5" else r_col_m)
            if r_col_p < 0.80 and min(r_ap, r_mp) >= 0.85:
                morph = "crush"
            elif ant_min <= mid_min:
                morph = "wedge"
            else:
                morph = "biconcave"

        adj_min = min(r_col_a, r_col_m, r_col_p)
        raw_ratios[label] = eff_ratio
        levels.append({
            "level": label,
            "heightRatio": round(eff_ratio, 3),
            "apRatio": round(float(r_ap), 3),
            "midRatio": round(float(r_mp), 3),
            "adjacentRefRatio": round(float(adj_min), 3),
            "anteriorHeightPx": round(float(frame["ha"]), 1),
            "middleHeightPx": round(float(frame["hm"]), 1),
            "posteriorHeightPx": round(float(frame["hp"]), 1),
            "heightLossPercent": round(float(height_loss), 1),
            "morphology": morph,
            "status": status,
            "severity": severity,
        })

        ant_a, ant_b = frame["ant_line"]
        post_a, post_b = frame["post_line"]
        cv2.line(overlay, tuple(ant_a.astype(int)), tuple(ant_b.astype(int)),
                 (0, 255, 255), line, cv2.LINE_AA)   # anterior height
        cv2.line(overlay, tuple(post_a.astype(int)), tuple(post_b.astype(int)),
                 (255, 0, 255), line, cv2.LINE_AA)   # posterior height
        if morph == "biconcave":
            mid_a, mid_b = frame["mid_line"]
            cv2.line(overlay, tuple(mid_a.astype(int)), tuple(mid_b.astype(int)),
                     (255, 255, 0), line, cv2.LINE_AA)

        cv2.circle(overlay, (int(centre[0]), int(centre[1])), radius, color, -1)
        io.draw_label(overlay, f"{label} {eff_ratio:.2f} ({status})",
                      centre + np.array([radius + 10, 0]), color, scale)

    worst_level = min(levels, key=lambda entry: entry["heightRatio"])
    severity = io.worst([entry["severity"] for entry in levels])

    io.draw_title(
        overlay,
        f"Min height ratio: {raw_ratios[worst_level['level']]:.2f} at {worst_level['level']} "
        f"({worst_level['status']})",
        scale,
    )
    io.save_overlay(overlay, args.output)

    # --- report ------------------------------------------------------------ #
    abnormal = [entry for entry in levels if entry["status"] != "Normal"]
    caveats = [
        "Column heights (anterior, middle, posterior) are measured perpendicular to "
        "the vertebra's endplate axis from the segmented polygon.",
        f"Projection orientation was auto-detected as {facing}-facing.",
        "A reduced height ratio is not specific to acute fracture — it also occurs "
        "with old healed osteoporotic fractures, Schmorl's nodes, and degenerative "
        "remodelling.",
        "Ratios are computed in image pixels with no DICOM spacing applied.",
    ]
    if unmeasurable:
        caveats.append(
            f"{len(unmeasurable)} vertebra(e) ({', '.join(unmeasurable)}) could not "
            "be measured — clipped by the edge of the image or implausible outline — "
            "and were excluded from fracture grading."
        )

    io.emit({
        "condition": CONDITION,
        "imagePath": args.output,
        "severity": severity,
        "confidence": round(confidence(vertebrae, levels), 3),
        "measurable": True,
        "metrics": {
            "measurement": "Genant/Eastell semiquantitative height ratios (intra-vertebral "
                           "Ha/Hp, Hm/Hp and column-matched adjacent Ha/adj_Ha, Hm/adj_Hm, "
                           "Hp/adj_Hp, plus L1-L4 Ha/adj_Hp & Hm/adj_Hp)",
            "units": "ratio (minimum column height / reference posterior height)",
            "detectedFacing": facing,
            "gradingScale": ">=0.80 Normal (<20% loss, Genant 0), "
                            "0.75-0.80 Mild (20-25% loss, Genant 1), "
                            "0.60-0.75 Fracture (25-40% loss, Genant 2 moderate), "
                            "<0.60 Fracture (>40% loss, Genant 3 severe)",
            "levelsMeasured": len(levels),
            "levelsUnmeasurable": unmeasurable,
            "worstLevel": worst_level["level"],
            "worstHeightRatio": worst_level["heightRatio"],
            "worstHeightLossPercent": worst_level["heightLossPercent"],
            "abnormalLevels": [entry["level"] for entry in abnormal],
            "perLevel": levels,
        },
        "summary": summarize(levels, abnormal, worst_level, facing),
        "caveats": caveats,
    })


def classify(ratio):
    for limit, status, severity, color in BANDS[:-1]:
        if ratio >= limit:
            return status, severity, color
    _, status, severity, color = BANDS[-1]
    return status, severity, color


def summarize(levels, abnormal, worst_level, facing):
    if not abnormal:
        return (
            f"All {len(levels)} measured vertebral bodies ({facing}-facing) stayed "
            f"within Genant's normal height band (>=0.80; <20% loss). The lowest "
            f"height ratio was {worst_level['heightRatio']:.2f} at "
            f"{worst_level['level']}, with no compression fracture detected."
        )

    described = ", ".join(
        f"{entry['level']} ratio {entry['heightRatio']:.2f} "
        f"({entry['heightLossPercent']:.0f}% height loss, {entry['morphology']} {entry['status']})"
        for entry in abnormal
    )
    return (
        f"{len(abnormal)} of {len(levels)} measured vertebral bodies fell below "
        f"Genant's 0.80 height-ratio threshold ({facing}-facing): {described}. "
        f"The most deformed is {worst_level['level']} at a ratio of "
        f"{worst_level['heightRatio']:.2f} ({worst_level['heightLossPercent']:.0f}% height loss)."
    )


def confidence(vertebrae, levels):
    """Measurement quality, not model probability."""
    coverage = len(levels) / max(len(vertebrae), 1)
    density = np.mean([min(len(v["points"]) / 8.0, 1.0) for v in vertebrae])
    return 0.4 + 0.35 * coverage + 0.25 * float(density)


if __name__ == "__main__":
    main()
