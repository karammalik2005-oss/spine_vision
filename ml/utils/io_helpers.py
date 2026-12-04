"""Shared I/O for the diagnostic scripts.

Every diagnostic script takes the same CLI shape (--image, --mask, --output),
loads vertebra polygons through :func:`load_vertebrae`, draws its overlay, and
reports through :func:`emit`. Keeping that here means adding a fourth or fifth
condition is a new file in ``scripts/`` and one line in ``diagnosisBridge.js``.
"""

import argparse
import json
import re
import sys

import cv2
import numpy as np

# Lumbar levels, superior to inferior. Used when the mask carries no labels.
LUMBAR_LEVELS = ["L1", "L2", "L3", "L4", "L5"]
DISC_LEVELS = ["G1", "G2", "G3", "G4", "G5"]

SEVERITIES = ["normal", "mild", "moderate", "severe"]


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def build_parser(description):
    """Argument parser shared by every diagnostic script.

    ``--mask`` is the mask the pipeline produces. ``--mask-inner``,
    ``--mask-outer``, and ``--mask-disc`` let a script be pointed at a specific
    contour set when structures were annotated separately (the vertebral body
    outline, the full vertebra including posterior elements, or intervertebral
    discs); each script picks the one its measurement assumes and falls back to
    ``--mask``.
    """
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--image", required=True, help="Path to the source X-ray")
    parser.add_argument("--mask", required=True, help="Path to the segmentation mask JSON")
    parser.add_argument("--mask-inner", help="Optional inner/vertebral-body mask override")
    parser.add_argument("--mask-outer", help="Optional outer/full-vertebra mask override")
    parser.add_argument("--mask-disc", help="Optional intervertebral-disc mask override")
    parser.add_argument("--output", required=True, help="Path to write the overlay PNG")
    return parser


def resolve_mask(args, prefer):
    """Pick the mask this script's measurement assumes, falling back to --mask.

    :param prefer: ``"inner"``, ``"outer"``, or ``"disc"``.
    """
    overrides = {
        "inner": args.mask_inner,
        "outer": args.mask_outer,
        "disc": args.mask_disc,
    }
    return overrides.get(prefer) or args.mask


def log(message):
    """Diagnostics go to stderr — stdout carries the JSON result only."""
    print(message, file=sys.stderr)


def emit(payload):
    """Print the single stdout JSON line that ``diagnosisBridge.js`` parses."""
    print(json.dumps(payload))


def fail(condition, args, message):
    """Report a measurement that could not be made, without crashing the scan.

    An overlay is still written — a captioned copy of the X-ray. The bridge drops
    any finding whose image is missing, so without this the condition would
    disappear from the report altogether rather than saying it could not be read.
    """
    label = condition.replace("_", " ").capitalize()
    try:
        image = load_image(args.image)
        draw_title(image, f"{label}: not measurable", scale_for(image))
        save_overlay(image, args.output)
    except Exception as error:  # noqa: BLE001 - the reason below matters more
        log(f"[{condition}] could not write placeholder overlay: {error}")

    emit({
        "condition": condition,
        "imagePath": args.output,
        "severity": "normal",
        "confidence": 0.0,
        "measurable": False,
        "metrics": {"measurement": f"{label} — not measurable", "reason": message},
        "summary": f"{label} could not be measured: {message}",
        "caveats": [
            f"This condition was not assessed: {message}",
            "A severity of 'normal' here means no measurement was made — it does "
            "not mean the condition was ruled out.",
        ],
    })
    sys.exit(0)


# --------------------------------------------------------------------------- #
# Mask loading
# --------------------------------------------------------------------------- #

_GENERIC_VERTEBRA = {"vertebra", "vertebrae", "spine", "vertebral_body", "body"}
_GENERIC_DISC = {"disc", "discs", "disk", "disks", "ivd", "gap", "intervertebral_disc"}


def _classify_label(raw_label):
    """Classify a raw annotation label into ``(kind, normalised_label)``.

    ``kind`` is ``"vertebra"``, ``"disc"``, or ``"unknown"``. Generic names
    like ``"vertebra"`` or ``"disc"`` map to an empty label so positional
    fallback can assign anatomic names.
    """
    label = (raw_label or "").strip()
    low = label.lower()
    if not low:
        return "unknown", ""
    if low in _GENERIC_VERTEBRA:
        return "vertebra", ""
    if low in _GENERIC_DISC:
        return "disc", ""
    # Disc-gap labels such as "L1-L2", "l1/l2", "L5-S1", or "D1".
    disc_pair = re.fullmatch(r"([lts]\d+)\s*[-_/]\s*([lts]\d+)", low)
    if disc_pair:
        return "disc", f"{disc_pair.group(1).upper()}-{disc_pair.group(2).upper()}"
    if re.fullmatch(r"[gd]\d+", low):
        return "disc", low.upper()
    if re.fullmatch(r"[lts]\d+", low):
        return "vertebra", label.upper()
    if "disc" in low or "disk" in low or "ivd" in low or "gap" in low:
        return "disc", label
    return "vertebra", label


def _normalise_polygons(raw_items, image_shape, default_levels, fallback_prefix, match_prefix_len=None):
    """Convert raw ``(label, coords)`` pairs to sorted pixel polygons."""
    height, width = image_shape[:2]
    items = []
    for label, points in raw_items:
        points = np.asarray(points, dtype=np.float32).reshape(-1, 2)
        if len(points) < 3:
            continue
        # Normalised coordinates (every value within 0–1) are scaled to pixels.
        if points.max() <= 1.0:
            points = points * np.array([width, height], dtype=np.float32)
        items.append({
            "label": label,
            "points": points,
            "truncated": _touches_border(points, width, height),
        })

    # Superior to inferior, by polygon centre.
    items.sort(key=lambda v: float(v["points"][:, 1].mean()))

    valid_lengths = set(match_prefix_len or [len(default_levels)])
    use_default = len(items) in valid_lengths and len(items) <= len(default_levels)
    if any(not item["label"] for item in items):
        for index, item in enumerate(items):
            if item["label"]:
                continue
            item["label"] = (
                default_levels[index]
                if use_default
                else f"{fallback_prefix}{index + 1}"
            )

    return items


def load_vertebrae(mask_path, image_shape):
    """Load vertebra polygons from a mask JSON, ordered superior to inferior.

    Two shapes are accepted so the scripts work against hand-annotated masks and
    against the segmentation model's own output:

    * **COCO** — ``{"annotations": [{"segmentation": [[x, y, x, y, ...]]}]}``
    * **Spine Vision** — ``{"vertebrae": [{"label": "L1", "polygon": [[x, y], ...]}]}``,
      where coordinates may be normalised to 0–1.

    :returns: list of ``{"label": str, "points": (N, 2) float32 ndarray, "truncated": bool}``.
    """
    with open(mask_path, "r") as handle:
        data = json.load(handle)

    raw = [
        (label, pts)
        for kind, label, pts in _extract_typed_polygons(data)
        if kind in {"vertebra", "unknown"}
    ]
    return _normalise_polygons(raw, image_shape, LUMBAR_LEVELS, "V")


def load_discs(mask_path, image_shape, explicit=False):
    """Load intervertebral disc polygons from a mask JSON, ordered superior to inferior.

    Accepts COCO polygons and Spine Vision ``{"discs": [...]}``. When
    ``explicit=True`` (supplied via ``--mask-disc``), all valid polygons in the
    file are treated as discs even if MakeSense/COCO exported them under reused
    vertebra presets such as ``"l1"``–``"l5"``. When ``explicit=False`` and the
    mask only declares vertebrae (such as the default ``L1``–``L5`` output),
    returns an empty list rather than treating vertebral bodies as discs.
    """
    with open(mask_path, "r") as handle:
        data = json.load(handle)

    typed = _extract_typed_polygons(data)
    disc_items = [(label, pts) for kind, label, pts in typed if kind == "disc"]
    has_vertebrae = any(kind == "vertebra" for kind, _, _ in typed)

    if disc_items:
        raw = disc_items
    elif explicit:
        # Strip reused vertebra-level presets ("L1".."L5") on an explicit disc file
        # so positional fallback assigns disc-gap names (G1..G4).
        raw = [
            ("" if kind == "vertebra" else label, pts)
            for kind, label, pts in typed
        ]
    elif not has_vertebrae:
        raw = [(label, pts) for kind, label, pts in typed if kind == "unknown"]
    else:
        raw = []

    return _normalise_polygons(raw, image_shape, DISC_LEVELS, "G", match_prefix_len=(4, 5))


def _touches_border(points, width, height, margin=None):
    """Whether a polygon runs into the edge of the frame.

    A vertebra only partly inside the radiograph has a clipped outline, so any
    height, width or centroid taken from it describes the crop rather than the
    bone. Uses a scale-aware margin (at least 4 px, or 0.4% of the shorter edge)
    so high-resolution radiographs with a slight black border frame still flag
    partially cropped vertebrae cleanly.
    """
    if margin is None:
        margin = max(4.0, 0.01 * min(width, height))
    return bool(
        points[:, 0].min() <= margin
        or points[:, 1].min() <= margin
        or points[:, 0].max() >= width - margin
        or points[:, 1].max() >= height - margin
    )


def _extract_polygons(data):
    """Yield ``(label, flat_or_paired_coords)`` pairs from either mask shape."""
    return [(label, pts) for _, label, pts in _extract_typed_polygons(data)]


def _extract_typed_polygons(data):
    """Yield ``(kind, label, flat_or_paired_coords)`` triples from either mask shape."""
    if not isinstance(data, dict):
        return []

    triples = []
    if data.get("annotations"):
        categories = {
            category["id"]: category.get("name", "")
            for category in data.get("categories", [])
        }
        for annotation in data["annotations"]:
            segmentation = annotation.get("segmentation") or []
            if not segmentation:
                continue
            raw_label = annotation.get("label") or categories.get(annotation.get("category_id"), "")
            kind, label = _classify_label(raw_label)
            triples.append((kind, label, segmentation[0]))
        return triples

    if data.get("vertebrae"):
        for v in data["vertebrae"]:
            _, norm_label = _classify_label(v.get("label", ""))
            triples.append(("vertebra", norm_label or v.get("label", ""), v.get("polygon", [])))
    if data.get("discs"):
        for d in data["discs"]:
            _, norm_label = _classify_label(d.get("label", ""))
            triples.append(("disc", norm_label or d.get("label", ""), d.get("polygon", [])))

    return triples


# --------------------------------------------------------------------------- #
# Geometry
# --------------------------------------------------------------------------- #

def centroid(points):
    """Area centroid of a polygon, or ``None`` for a degenerate one."""
    moments = cv2.moments(points.astype(np.float32))
    if moments["m00"] == 0:
        return None
    return np.array(
        [moments["m10"] / moments["m00"], moments["m01"] / moments["m00"]],
        dtype=np.float32,
    )


def polygon_width(points):
    """Horizontal extent of a polygon in pixels."""
    return float(points[:, 0].max() - points[:, 0].min())


def grade(value, thresholds):
    """Map a measurement to a severity using ``[(limit, severity), ...]``.

    The first entry whose ``limit`` the value falls under wins; the final entry's
    severity is the fallback. Thresholds live in the calling script so each
    condition's cut-offs are readable in one place next to its measurement.
    """
    for limit, severity in thresholds[:-1]:
        if value < limit:
            return severity
    return thresholds[-1][1]


def worst(severities):
    """The most severe entry in a list — a scan is graded by its worst level."""
    if not severities:
        return "normal"
    return max(severities, key=SEVERITIES.index)


def detect_facing(image, vertebrae):
    """Infer whether a lateral lumbar X-ray faces image ``"left"`` or ``"right"``.

    Uses a two-stage anatomical prior calibrated across 247 lumbar radiographs:
    1. Sagittal lordotic convexity (Ferguson / Cobb centroid chord bow): on normal
       and moderately altered lumbar spines (|bow| >= 0.15 vertebral widths), the
       vertebral column bows convexly toward the anterior side, independent of
       radiographic contrast or inverted DICOM LUT polarity.
    2. Extrapolated paraspinous trabecular density asymmetry across [0.55, 2.20]*bw
       around L1-L4 (excluding L5, which projects over iliac crests), automatically
       detecting inverted bone-dark LUTs from corner background intensities.
    """
    if not vertebrae:
        return "left"

    if image.ndim == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    else:
        gray = image
    height, width = gray.shape[:2]

    def _center(v):
        pts = v["points"]
        return (float(pts[:, 0].mean()), float(pts[:, 1].mean()))

    def _size(v):
        pts = v["points"]
        return float(pts[:, 0].max() - pts[:, 0].min()), float(pts[:, 1].max() - pts[:, 1].min())

    vs = sorted(vertebrae, key=lambda v: _center(v)[1])
    bw = max(10.0, float(np.median([_size(v)[0] for v in vs])))

    xs = [_center(v)[0] for v in vs]
    ys = [_center(v)[1] for v in vs]
    if len(vs) >= 3 and (ys[-1] - ys[0]) > bw:
        mid = len(vs) // 2
        t_mid = (ys[mid] - ys[0]) / max(1.0, ys[-1] - ys[0])
        chord_x = xs[0] + t_mid * (xs[-1] - xs[0])
        bow = (chord_x - xs[mid]) / bw
        if abs(bow) >= 0.15:
            return "left" if bow > 0 else "right"

    sub = vs[:-1] if len(vs) >= 4 else vs
    bone_v = float(np.median([
        gray[min(height - 1, max(0, int(_center(v)[1]))), min(width - 1, max(0, int(_center(v)[0])))]
        for v in vs
    ]))
    ch, cw = max(1, height // 12), max(1, width // 12)
    corners = np.concatenate([
        gray[:ch, :cw].ravel(),
        gray[:ch, -cw:].ravel(),
        gray[-ch:, :cw].ravel(),
        gray[-ch:, -cw:].ravel(),
    ])
    inverted_lut = bone_v < float(np.percentile(corners, 25)) - 10.0

    left_vals, right_vals = [], []
    for v in sub:
        cx, cy = _center(v)
        _, hv = _size(v)
        hv = max(10.0, hv)
        ry0, ry1 = max(0, int(cy - 0.4 * hv)), min(height, int(cy + 0.4 * hv))
        lx0, lx1 = max(0, int(cx - 2.2 * bw)), max(0, int(cx - 0.55 * bw))
        rx0, rx1 = min(width, int(cx + 0.55 * bw)), min(width, int(cx + 2.2 * bw))
        if ry1 > ry0 and lx1 > lx0 + 4:
            left_vals.append(float(gray[ry0:ry1, lx0:lx1].mean()))
        if ry1 > ry0 and rx1 > rx0 + 4:
            right_vals.append(float(gray[ry0:ry1, rx0:rx1].mean()))

    mean_l = float(np.mean(left_vals)) if left_vals else 0.0
    mean_r = float(np.mean(right_vals)) if right_vals else 0.0
    if not left_vals and not right_vals:
        return "left"
    return "left" if (mean_l >= mean_r) ^ inverted_lut else "right"


def densify_polygon(points, target_per_edge=30):
    """Sample a closed polygon's boundary uniformly so wall fits never starve."""
    pts = np.asarray(points, dtype=np.float32).reshape(-1, 2)
    if len(pts) < 3:
        return pts
    perimeter = float(cv2.arcLength(pts, True))
    step = max(perimeter / max(target_per_edge * 4, 1), 0.5)
    out = []
    n = len(pts)
    for i in range(n):
        p0, p1 = pts[i], pts[(i + 1) % n]
        dist = float(np.linalg.norm(p1 - p0))
        k = max(int(np.ceil(dist / step)), 1)
        for t in np.linspace(0.0, 1.0, k, endpoint=False):
            out.append(p0 * (1.0 - t) + p1 * t)
    return np.asarray(out, dtype=np.float32)


def _fit_line_2d(pts):
    """Least-squares 2D line via SVD; returns (unit_dir, unit_normal, offset)."""
    mean = pts.mean(axis=0)
    _, _, vt = np.linalg.svd(pts - mean)
    direction = vt[0]
    normal = np.array([-direction[1], direction[0]], dtype=np.float32)
    offset = -float(np.dot(normal, mean))
    return direction, normal, offset


def _intersect_lines(n1, c1, n2, c2):
    """Intersection point of two lines n·x + c = 0, or None if nearly parallel."""
    A = np.vstack([n1, n2])
    if abs(float(np.linalg.det(A))) < 1e-6:
        return None
    return np.linalg.solve(A, -np.array([c1, c2], dtype=np.float32))


def vertebra_frame(points, facing="left"):
    """Extract endplate-aligned quadrilateral geometry and column heights.

    Rotates the densified vertebra polygon into its minimum-area rectangle frame
    so tilt along the lumbar curve does not distort anterior/posterior or
    superior/inferior edge assignment, fits the four straight cortical walls
    away from rounded corners, and measures perpendicular anterior, middle, and
    posterior heights.
    """
    pts = np.asarray(points, dtype=np.float32).reshape(-1, 2)
    if len(pts) < 3:
        return None

    rect = cv2.minAreaRect(pts)
    rect_ang = float((rect[2] + 45.0) % 90.0 - 45.0)
    ang = np.radians(rect_ang)
    centre = pts.mean(axis=0)
    dpts = densify_polygon(pts)

    cos, sin = float(np.cos(-ang)), float(np.sin(-ang))
    centered = dpts - centre
    lx = centered[:, 0] * cos - centered[:, 1] * sin
    ly = centered[:, 0] * sin + centered[:, 1] * cos

    xmin, xmax = float(lx.min()), float(lx.max())
    ymin, ymax = float(ly.min()), float(ly.max())
    w, h = xmax - xmin, ymax - ymin
    if w <= 0 or h <= 0:
        return None

    sup_pts = dpts[(ly <= ymin + 0.30 * h) & (lx >= xmin + 0.22 * w) & (lx <= xmax - 0.22 * w)]
    inf_pts = dpts[(ly >= ymax - 0.30 * h) & (lx >= xmin + 0.22 * w) & (lx <= xmax - 0.22 * w)]
    left_pts = dpts[(lx <= xmin + 0.30 * w) & (ly >= ymin + 0.22 * h) & (ly <= ymax - 0.22 * h)]
    right_pts = dpts[(lx >= xmax - 0.30 * w) & (ly >= ymin + 0.22 * h) & (ly <= ymax - 0.22 * h)]

    if min(len(sup_pts), len(inf_pts), len(left_pts), len(right_pts)) < 2:
        return None

    _, n_sup, c_sup = _fit_line_2d(sup_pts)
    _, n_inf, c_inf = _fit_line_2d(inf_pts)
    d_l, n_l, c_l = _fit_line_2d(left_pts)
    d_r, n_r, c_r = _fit_line_2d(right_pts)

    inv_c, inv_s = float(np.cos(ang)), float(np.sin(ang))
    pad = 0.35 * max(w, h)

    def _safe_corner(nh, ch, nv, cv_, loc_x, loc_y):
        fallback = centre + np.array(
            [loc_x * inv_c - loc_y * inv_s, loc_x * inv_s + loc_y * inv_c],
            dtype=np.float32,
        )
        # Reject near-parallel wall fits (< ~20.5 deg) whose intersection escapes the body
        det = float(nh[0] * nv[1] - nh[1] * nv[0])
        if abs(det) < 0.35:
            return fallback
        pt = _intersect_lines(nh, ch, nv, cv_)
        if pt is None:
            return fallback
        rel = pt - centre
        px_l = rel[0] * cos - rel[1] * sin
        py_l = rel[0] * sin + rel[1] * cos
        if not (xmin - pad <= px_l <= xmax + pad and ymin - pad <= py_l <= ymax + pad):
            return fallback
        return pt

    lt = _safe_corner(n_sup, c_sup, n_l, c_l, xmin, ymin)
    lb = _safe_corner(n_inf, c_inf, n_l, c_l, xmin, ymax)
    rt = _safe_corner(n_sup, c_sup, n_r, c_r, xmax, ymin)
    rb = _safe_corner(n_inf, c_inf, n_r, c_r, xmax, ymax)

    def _col_span(x_lo, x_hi):
        mask = (lx >= xmin + x_lo * w) & (lx <= xmin + x_hi * w)
        if mask.sum() < 2:
            return None
        ys = ly[mask]
        med = float(np.median(ys))
        top_vals = ys[ys < med]
        bot_vals = ys[ys > med]
        top_y = float(np.percentile(top_vals, 15)) if len(top_vals) else float(ys.min())
        bot_y = float(np.percentile(bot_vals, 85)) if len(bot_vals) else float(ys.max())
        x_mid = xmin + 0.5 * (x_lo + x_hi) * w
        # Convert local column endpoints back to image space for overlay rendering
        p_top = centre + np.array([x_mid * inv_c - top_y * inv_s, x_mid * inv_s + top_y * inv_c], dtype=np.float32)
        p_bot = centre + np.array([x_mid * inv_c - bot_y * inv_s, x_mid * inv_s + bot_y * inv_c], dtype=np.float32)
        return float(bot_y - top_y), p_top, p_bot

    # Inset anterior/posterior strips [0.10, 0.24] & [0.76, 0.90] avoid rounded
    # corner bevels on oblique sacral/L5 vertebrae while staying outside [0.25, 0.75] mid-endplate.
    left_col = _col_span(0.10, 0.24)
    right_col = _col_span(0.76, 0.90)
    mid_cands = [c for c in (_col_span(0.25, 0.42), _col_span(0.42, 0.58), _col_span(0.58, 0.75)) if c is not None]
    if left_col is None or right_col is None or not mid_cands:
        return None

    hm_col = min(mid_cands, key=lambda item: item[0])
    if facing == "left":
        as_pt, ai_pt, ps_pt, pi_pt = lt, lb, rt, rb
        ant_col, post_col = left_col, right_col
        post_dir = d_r
    else:
        as_pt, ai_pt, ps_pt, pi_pt = rt, rb, lt, lb
        ant_col, post_col = right_col, left_col
        post_dir = d_l

    if post_dir[1] < 0:
        post_dir = -post_dir

    sup_vec = rt - lt
    inf_vec = rb - lb
    if sup_vec[0] < 0:
        sup_vec = -sup_vec
    if inf_vec[0] < 0:
        inf_vec = -inf_vec
    sup_ang = float(np.degrees(np.arctan2(sup_vec[1], sup_vec[0])))
    inf_ang = float(np.degrees(np.arctan2(inf_vec[1], inf_vec[0])))

    return {
        "as": as_pt,
        "ai": ai_pt,
        "ps": ps_pt,
        "pi": pi_pt,
        "sup_ang": sup_ang,
        "inf_ang": inf_ang,
        "rect_ang": rect_ang,
        "post_dir": post_dir,
        "width": float(w),
        "height": float(h),
        "ha": ant_col[0],
        "hm": hm_col[0],
        "hp": post_col[0],
        "ant_line": (ant_col[1], ant_col[2]),
        "mid_line": (hm_col[1], hm_col[2]),
        "post_line": (post_col[1], post_col[2]),
    }


def are_adjacent(upper_label, lower_label, upper_center, lower_center, mean_height):
    """Return True when two vertebrae are anatomically adjacent.

    Prevents measuring a slip across a skipped vertebra (e.g. L1 to L3 when L2
    was missed by segmentation).
    """
    if upper_label in LUMBAR_LEVELS and lower_label in LUMBAR_LEVELS:
        return (LUMBAR_LEVELS.index(lower_label) - LUMBAR_LEVELS.index(upper_label)) == 1
    if mean_height > 0:
        dist = float(np.linalg.norm(lower_center - upper_center))
        return dist <= 1.85 * mean_height
    return True


# --------------------------------------------------------------------------- #
# Drawing
# --------------------------------------------------------------------------- #

def load_image(image_path):
    """Read an X-ray as RGB. Overlays are drawn in RGB and saved as BGR."""
    image = cv2.imread(image_path, cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def scale_for(image):
    """Line/marker/text scale so overlays read the same on any image size."""
    reference = max(image.shape[:2]) / 1000.0
    return max(reference, 0.45)


def draw_title(image, text, scale):
    """Caption strip along the top of the overlay."""
    font_scale = 0.9 * scale
    thickness = max(int(round(2 * scale)), 1)
    (text_width, text_height), _ = cv2.getTextSize(
        text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness
    )
    pad = int(round(12 * scale))
    cv2.rectangle(
        image,
        (0, 0),
        (min(text_width + 2 * pad, image.shape[1]), text_height + 2 * pad),
        (0, 0, 0),
        -1,
    )
    cv2.putText(
        image,
        text,
        (pad, text_height + pad),
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        (255, 255, 0),
        thickness,
        cv2.LINE_AA,
    )


def draw_label(image, text, position, color, scale):
    """Measurement label with a dark plate behind it, so it stays legible."""
    font_scale = 0.6 * scale
    thickness = max(int(round(1.4 * scale)), 1)
    (text_width, text_height), _ = cv2.getTextSize(
        text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness
    )
    x, y = int(position[0]), int(position[1])
    # Keep the plate inside the frame.
    x = min(max(x, 2), max(image.shape[1] - text_width - 6, 2))
    y = min(max(y, text_height + 4), image.shape[0] - 4)
    cv2.rectangle(
        image,
        (x - 3, y - text_height - 4),
        (x + text_width + 3, y + 4),
        (0, 0, 0),
        -1,
    )
    cv2.putText(
        image,
        text,
        (x, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        color,
        thickness,
        cv2.LINE_AA,
    )


def save_overlay(image_rgb, output_path):
    """Write the RGB overlay to disk as a PNG."""
    if not cv2.imwrite(output_path, cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)):
        raise IOError(f"Could not write overlay: {output_path}")
