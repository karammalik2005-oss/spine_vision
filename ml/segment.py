"""Stage 2 — vertebra and intervertebral disc-gap segmentation.

Runs trained YOLO11 segmentation models over a lateral lumbar X-ray and
writes the polygons consumed by the diagnostic scripts:

    python3 ml/segment.py --image <x-ray> --output <mask.json> [--mode vertebrae|disc] [--weights <pt>]

Writes ``mask.json`` / ``mask.disc.json`` in COCO form — the same shape as the
hand-annotated masks in the dataset, so predicted and annotated masks are
interchangeable downstream:

    {"images": [{"id": 1, "file_name": ..., "width": w, "height": h}],
     "annotations": [{"id": 1, "image_id": 1, "category_id": 1,
                      "segmentation": [[x, y, x, y, ...]], "bbox": [...],
                      "area": ..., "score": 0.91, "iscrowd": 0}],
     "categories": [{"id": 1, "name": "L1"}, ... {"id": 5, "name": "L5"}]}
     # or G1..G4 when --mode disc

Coordinates are absolute pixels. Category ids are 1-indexed while YOLO classes
are 0-indexed, so they are shifted on the way out.
"""

import argparse
import json
import os
import re
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from utils import io_helpers as io  # noqa: E402

# Levels the models were trained on, in class-index order.
CLASS_LEVELS = ["L1", "L2", "L3", "L4", "L5"]
DISC_CLASS_LEVELS = ["G1", "G2", "G3", "G4"]

# Kept inside the project so the checkout is self-contained. Git-ignored, since
# weights are tens of megabytes and are distributed separately.
_MODELS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
DEFAULT_WEIGHTS = os.path.join(_MODELS_DIR, "best.pt")
DEFAULT_DISC_WEIGHTS = os.path.join(_MODELS_DIR, "disc_gap.pt")

# Below this the detection is noise rather than an anatomical structure.
DEFAULT_CONFIDENCE = 0.25
OVERLAP_IOU_THRESHOLD = 0.45

MODE_CONFIG = {
    "vertebrae": {
        "levels": CLASS_LEVELS,
        "target_count": 5,
        "noun": "vertebrae",
        "count_key": "vertebraeFound",
        "default_weights": DEFAULT_WEIGHTS,
        "pad_fracs": (0.35, 0.70, 1.00),
        "clahe_pad_fracs": (0.0, 0.40),
    },
    "disc": {
        "levels": DISC_CLASS_LEVELS,
        "target_count": 4,
        "noun": "disc gaps",
        "count_key": "discsFound",
        "default_weights": DEFAULT_DISC_WEIGHTS,
        "default_imgsz": 1024,
        "pad_fracs": (0.25, 0.50),
        "clahe_pad_fracs": (0.0, 0.30),
    },
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", required=True, help="Path to the source X-ray")
    parser.add_argument("--output", required=True, help="Path to write mask JSON")
    parser.add_argument(
        "--mode",
        choices=sorted(MODE_CONFIG.keys()),
        default="vertebrae",
        help="Structure to segment: vertebrae (L1-L5) or disc (G1-G4)",
    )
    parser.add_argument(
        "--weights",
        default=None,
        help="Path to the .pt weights (defaults to models/best.pt or models/disc_gap.pt)",
    )
    parser.add_argument("--conf", type=float, default=DEFAULT_CONFIDENCE,
                        help="Minimum detection confidence")
    parser.add_argument("--imgsz", type=int, default=None,
                        help="Optional inference image size override (e.g. 1024 for disc gaps)")
    args = parser.parse_args()

    config = MODE_CONFIG[args.mode]
    weights_path = args.weights or config["default_weights"]
    if not os.path.exists(weights_path):
        raise FileNotFoundError(f"Segmentation weights not found: {weights_path}")

    # Imported here, not at module scope: loading ultralytics pulls in torch,
    # which costs seconds even when the run is going to fail on its arguments.
    from ultralytics import YOLO

    image = io.load_image(args.image)
    height, width = image.shape[:2]

    model = YOLO(weights_path)
    _validate_model_names(model, args.mode, weights_path)

    detections = predict_adaptive(
        model,
        args.image,
        image,
        conf=args.conf,
        mode=args.mode,
        imgsz=args.imgsz if args.imgsz is not None else config.get("default_imgsz"),
    )
    # Superior to inferior, so annotation order matches anatomic order.
    detections.sort(key=lambda d: float(d["points"][:, 1].mean()))
    if args.mode == "disc":
        detections = _normalise_disc_detections(detections)

    levels = config["levels"]
    mask = {
        "images": [{
            "id": 1,
            "file_name": os.path.basename(args.image),
            "width": width,
            "height": height,
        }],
        "annotations": [to_annotation(index, d) for index, d in enumerate(detections)],
        "categories": [
            {"id": index + 1, "name": level} for index, level in enumerate(levels)
        ],
        "model": os.path.basename(weights_path),
    }

    os.makedirs(os.path.dirname(os.path.abspath(args.output)) or ".", exist_ok=True)
    with open(args.output, "w") as handle:
        json.dump(mask, handle)

    io.log(f"[segment:{args.mode}] {len(detections)} {config['noun']} -> {args.output}")
    io.emit({
        "maskPath": args.output,
        "mode": args.mode,
        config["count_key"]: len(detections),
        "levels": [d["label"] for d in detections],
        "model": os.path.basename(weights_path),
    })


def to_annotation(index, detection):
    """One COCO annotation from a detected polygon."""
    points = detection["points"]
    x_min, y_min = float(points[:, 0].min()), float(points[:, 1].min())
    x_max, y_max = float(points[:, 0].max()), float(points[:, 1].max())

    return {
        "id": index + 1,
        "image_id": 1,
        # COCO categories are 1-indexed; YOLO classes are 0-indexed.
        "category_id": detection["class_id"] + 1,
        "segmentation": [[float(value) for point in points for value in point]],
        "bbox": [x_min, y_min, x_max - x_min, y_max - y_min],
        "area": float(cv2.contourArea(points.astype(np.float32))),
        "score": round(detection["confidence"], 4),
        "iscrowd": 0,
    }


def _bbox_iou(box_a, box_b):
    """Axis-aligned IoU between two [x1, y1, x2, y2] boxes."""
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, box_a[2] - box_a[0]) * max(0.0, box_a[3] - box_a[1])
    area_b = max(0.0, box_b[2] - box_b[0]) * max(0.0, box_b[3] - box_b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


def _model_class_names(model):
    """Return class names dict {id: name} regardless of Ultralytics dict/list form."""
    names = getattr(model, "names", None)
    if isinstance(names, dict):
        return {int(k): str(v).strip() for k, v in names.items()}
    if isinstance(names, (list, tuple)):
        return {idx: str(v).strip() for idx, v in enumerate(names)}
    return {}


def _validate_model_names(model, mode, weights_path):
    """Guard against feeding COCO-80 / mismatched checkpoints into spine modes."""
    if mode != "disc":
        return

    names = _model_class_names(model)
    values = list(names.values())
    if len(values) >= 20:
        preview = ", ".join(values[:5])
        raise ValueError(
            f"Disc-gap weights '{weights_path}' contain {len(values)} generic classes "
            f"(e.g. {preview}) — expected a trained G1-G4 disc-gap model, not COCO pretrained weights. "
            f"Run training in Disc_Gap_Segmentation.ipynb and place best.pt at {DEFAULT_DISC_WEIGHTS}."
        )

    allowed = re.compile(r"^([gdl][1-5]|disc|disk|ivd|gap|[0-4])$", re.IGNORECASE)
    if values and not all(allowed.match(v) for v in values):
        raise ValueError(
            f"Disc-gap weights '{weights_path}' expose unexpected classes {values}; "
            f"expected G1-G4 (or remappable disc/L1-L4 gap classes)."
        )


def _normalise_disc_detections(detections):
    """Ensure disc-gap detections ALWAYS carry standardized G1..G4 labels & 0..3 class_ids.

    Handles both native G1-G4 predictions and legacy/reused L1-L4 / D1-D4 / generic
    disc labels by sorting superior-to-inferior and assigning G1..G4 cleanly.
    """
    normalised = []
    seen = set()
    ordered = sorted(detections, key=lambda d: float(d["points"][:, 1].mean()))

    for idx, det in enumerate(ordered):
        raw = str(det.get("label", "")).strip().upper()
        match = re.fullmatch(r"[GDL]([1-4])", raw)
        candidate = f"G{match.group(1)}" if match else None
        if candidate is None or candidate in seen:
            candidate = next((lvl for lvl in DISC_CLASS_LEVELS if lvl not in seen), None)
        if candidate is None:
            continue
        seen.add(candidate)
        updated = dict(det)
        updated["label"] = candidate
        updated["class_id"] = DISC_CLASS_LEVELS.index(candidate)
        normalised.append(updated)

    normalised.sort(key=lambda d: float(d["points"][:, 1].mean()))
    return normalised


def extract_detections(results, names, default_levels=CLASS_LEVELS):
    """Detected polygons in image pixels, one per anatomical level.

    Applies two deduplication steps:
    1. Keeps the highest-confidence detection per class label.
    2. Runs class-agnostic IoU suppression so two different labels cannot
       fire on the same physical structure when confidence is borderline.
    """
    if results.masks is None or len(results.masks) == 0:
        return []

    candidates = []
    boxes = results.boxes

    for index, polygon in enumerate(results.masks.xy):
        # A COCO polygon needs three points to have an area.
        if len(polygon) < 3:
            continue

        class_id = int(boxes.cls[index].item())
        confidence = float(boxes.conf[index].item())
        label = names.get(class_id, "") if isinstance(names, dict) else ""
        if not label:
            label = (
                default_levels[class_id]
                if class_id < len(default_levels)
                else f"S{class_id + 1}"
            )

        pts = np.asarray(polygon, dtype=np.float32)
        bbox = [
            float(pts[:, 0].min()), float(pts[:, 1].min()),
            float(pts[:, 0].max()), float(pts[:, 1].max()),
        ]
        candidates.append({
            "label": label,
            "class_id": class_id,
            "points": pts,
            "bbox": bbox,
            "confidence": confidence,
        })

    # Greedy NMS by confidence: prevents duplicate polygons on one structure,
    # and ensures at most one detection survives per class label.
    candidates.sort(key=lambda d: d["confidence"], reverse=True)
    kept = []
    seen_labels = set()
    for det in candidates:
        if det["label"] in seen_labels:
            continue
        if any(_bbox_iou(det["bbox"], k["bbox"]) > OVERLAP_IOU_THRESHOLD for k in kept):
            continue
        seen_labels.add(det["label"])
        kept.append(det)

    return kept


# Backwards-compatible alias for any external caller importing extract_vertebrae.
extract_vertebrae = extract_detections


def _predict_kwargs(conf, imgsz=None):
    kwargs = {"conf": conf, "verbose": False}
    if imgsz:
        kwargs["imgsz"] = int(imgsz)
    return kwargs


def _run_padded_pass(model, src_bgr, pad_frac, conf, width, height, default_levels=CLASS_LEVELS, imgsz=None):
    """Run YOLO prediction with optional zero-padding and map masks back into image pixels."""
    ph = int(height * pad_frac)
    pw = int(width * pad_frac)
    padded = (
        src_bgr
        if pad_frac <= 0.0
        else cv2.copyMakeBorder(src_bgr, ph, ph, pw, pw, cv2.BORDER_CONSTANT, value=(0, 0, 0))
    )
    res = model.predict(
        source=padded,
        iou=OVERLAP_IOU_THRESHOLD,
        **_predict_kwargs(conf, imgsz=imgsz),
    )[0]
    raw_dets = extract_detections(res, model.names, default_levels=default_levels)
    mapped = []
    shift = np.array([pw, ph], dtype=np.float32)
    for det in raw_dets:
        pts = np.asarray(det["points"], dtype=np.float32).copy() - shift
        cx = float(pts[:, 0].mean())
        cy = float(pts[:, 1].mean())
        if not (-0.08 * width <= cx <= 1.08 * width and -0.08 * height <= cy <= 1.08 * height):
            continue
        pts[:, 0] = np.clip(pts[:, 0], 0.0, width - 1.0)
        pts[:, 1] = np.clip(pts[:, 1], 0.0, height - 1.0)
        nd = dict(det)
        nd["points"] = pts
        nd["bbox"] = [
            float(pts[:, 0].min()), float(pts[:, 1].min()),
            float(pts[:, 0].max()), float(pts[:, 1].max()),
        ]
        mapped.append(nd)
    return mapped


def predict_adaptive(model, image_path, image_rgb, conf=DEFAULT_CONFIDENCE, mode="vertebrae", imgsz=None):
    """Run standard YOLO segmentation; fall back to padded multi-scale + CLAHE when <target found.

    Tightly cropped clinical screenshots and collapsed bodies/gaps shrink relative to the
    training field of view; black zero-padding restores natural scale without affecting
    unclipped full-spine scans (which take the single fast pass).
    """
    config = MODE_CONFIG[mode]
    levels = config["levels"]
    target_count = config["target_count"]

    # verbose=False keeps ultralytics' banner off stdout, which carries only the result JSON.
    results = model.predict(source=image_path, **_predict_kwargs(conf, imgsz=imgsz))[0]
    base_dets = extract_detections(results, model.names, default_levels=levels)
    if len(base_dets) >= target_count:
        return base_dets

    height, width = image_rgb.shape[:2]
    bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    clahe_gray = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8)).apply(gray)
    clahe_bgr = cv2.cvtColor(clahe_gray, cv2.COLOR_GRAY2BGR)

    candidates = [base_dets]
    fb_conf = min(conf, 0.18)
    for pad_frac in config["pad_fracs"]:
        candidates.append(
            _run_padded_pass(model, bgr, pad_frac, fb_conf, width, height, default_levels=levels, imgsz=imgsz)
        )

    cl_conf = min(conf, 0.12)
    for pad_frac in config["clahe_pad_fracs"]:
        candidates.append(
            _run_padded_pass(model, clahe_bgr, pad_frac, cl_conf, width, height, default_levels=levels, imgsz=imgsz)
        )

    return max(candidates, key=lambda ds: (min(len(ds), target_count), sum(d["confidence"] for d in ds)))


if __name__ == "__main__":
    main()
