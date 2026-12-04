"""Shared lightweight ML feature extraction and calibrated inference helpers.

All features here are domain-invariant radiographic measurements (centroid spline
curvature for lordosis; cortical endplate step-offs, focal George's line
discontinuities, and SoftArgmaxCornerNet intervertebral corner localization for
spondylolisthesis). Image dimensions, crop counts, and non-radiographic image
statistics are never used.
"""

import json
import os
from functools import lru_cache

import cv2
import numpy as np

from utils import io_helpers as io

MODELS_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models"
)

LORDOSIS_FEATURES = [
    "spline_cobb",
    "spline_signed",
    "max_bow",
    "mean_bow",
    "mid_bow",
    "quad_k",
]

SPOND_FEATURES = [
    "max_antero",
    "bot_max_antero",
    "max_mid_step",
    "max_yolo_cons",
    "focal_jump",
    "george_excess",
    "s1_soft_sl",
    "s1_soft_cons",
    "max_soft_l15",
    "max_soft_cons",
    "max_joint_sl",
    "soft_jump",
    "top2_comb",
    "mean_slip",
    "severe_retro",
]


def _sigmoid(x):
    return float(1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0))))


def _silu(vec):
    clipped = np.clip(vec, -30.0, 30.0)
    return vec / (1.0 + np.exp(-clipped))


def predict_logreg_numpy(spec, vec):
    """Evaluate a serialized standardized logistic regression model."""
    mu = np.asarray(spec["mu"], dtype=np.float64)
    sd = np.asarray(spec["sd"], dtype=np.float64)
    w = np.asarray(spec["w"], dtype=np.float64)
    x = (vec - mu) / np.maximum(sd, 1e-6)
    return _sigmoid(float(np.dot(x, w) + spec["b"]))


def predict_mlp_numpy(spec, vec):
    """Evaluate a serialized SiLU MLP purely in NumPy (zero torch import needed)."""
    mu = np.asarray(spec["mu"], dtype=np.float64)
    sd = np.asarray(spec["sd"], dtype=np.float64)
    h = (vec - mu) / np.maximum(sd, 1e-6)
    layers = spec["layers"]
    for idx, layer in enumerate(layers):
        W = np.asarray(layer["W"], dtype=np.float64)
        b = np.asarray(layer["b"], dtype=np.float64)
        h = W @ h + b
        if idx < len(layers) - 1:
            h = _silu(h)
    return _sigmoid(float(h[0]))


def _eval_tree(tree, vec):
    nd = tree
    while not nd["leaf"]:
        nd = nd["l"] if vec[nd["f"]] <= nd["th"] else nd["r"]
    return float(nd["val"])


def predict_gbdt_numpy(models, vec):
    """Evaluate an ensemble of serialized regression trees producing probabilities."""
    probs = []
    for m in models:
        score = float(m["f0"])
        step = float(m["step"])
        for tr in m["trees"]:
            score += step * _eval_tree(tr, vec)
        probs.append(_sigmoid(score))
    return float(np.mean(probs))


# --------------------------------------------------------------------------- #
# Lumbar Lordosis feature extraction & calibration
# --------------------------------------------------------------------------- #

def extract_lordosis_features(entries, facing, endplate_cobb):
    """Compute dimensionless Chen/Harrison centroid-spline curvature features.

    Expects `entries` ordered superior -> inferior, each having `centroid` and `frame`.
    """
    if len(entries) < 3:
        return None
    pts = np.array([e["centroid"] for e in entries], dtype=np.float64)
    ys, xs = pts[:, 1], pts[:, 0]
    chord_len = float(np.hypot(xs[-1] - xs[0], ys[-1] - ys[0]))
    if chord_len < 1e-5:
        return None

    v_tb = np.array([xs[-1] - xs[0], ys[-1] - ys[0]], dtype=np.float64) / chord_len
    ant_n = np.array([v_tb[1], -v_tb[0]]) if facing == "right" else np.array([-v_tb[1], v_tb[0]])
    if (ant_n[0] > 0 and facing == "left") or (ant_n[0] < 0 and facing == "right"):
        ant_n = -ant_n
    proj_ant = np.array([float(np.dot(p - pts[0], ant_n)) for p in pts], dtype=np.float64)

    yn = (ys - ys[0]) / chord_len
    xn = (xs - xs[0]) / chord_len
    coeffs = np.polyfit(yn, xn, deg=2)
    deriv = np.polyder(np.poly1d(coeffs))
    slope_top = float(deriv(yn[0]))
    slope_bot = float(deriv(yn[-1]))
    spline_cobb = float(np.degrees(abs(np.arctan(slope_bot) - np.arctan(slope_top))))
    reversed_curve = (
        (facing == "right" and slope_top < slope_bot)
        or (facing == "left" and slope_top > slope_bot)
    )
    spline_signed = -spline_cobb if reversed_curve else spline_cobb
    quad_k = (-float(coeffs[0])) if facing == "right" else float(coeffs[0])

    return {
        "cobb": float(endplate_cobb),
        "spline_cobb": spline_cobb,
        "spline_signed": spline_signed,
        "max_bow": float(proj_ant.max()) / chord_len,
        "mean_bow": float(proj_ant.mean()) / chord_len,
        "mid_bow": float(proj_ant[len(proj_ant) // 2]) / chord_len,
        "quad_k": quad_k,
    }


@lru_cache(maxsize=1)
def _load_lordosis_model():
    path = os.path.join(MODELS_DIR, "lordosis_classifier.json")
    with open(path) as handle:
        return json.load(handle)


def score_lordosis_dict(feat_dict, spec):
    """Score extracted lordosis features with a loaded model dictionary."""
    vec = np.array([feat_dict[k] for k in spec["features"]], dtype=np.float64)
    p_lr = predict_logreg_numpy(spec["logreg"], vec)
    p_mlp = predict_mlp_numpy(spec["mlp"], vec)
    return 0.5 * p_lr + 0.5 * p_mlp


def predict_lordosis_hypo_prob(feat_dict):
    """Return ensemble probability that sagittal curvature is hypolordotic."""
    return score_lordosis_dict(feat_dict, _load_lordosis_model())


def calibrate_lordosis_angle(p_hypo, endplate_cobb, spline_signed, threshold=0.50):
    """Map (hypolordosis probability, endplate Cobb, signed spline) into L1-L5 degrees.

    - Hyperlordosis (>48 deg endplate Cobb) keeps its direct Cobb measurement.
    - Hypolordosis (p_hypo >= threshold) maps monotonically into <20 deg so reported
      angle, severity band, and LLM narrative always agree.
    - Normal (p_hypo < threshold) preserves raw endplate Cobb when inside 20-48 deg
      or smoothly anchors clipped normal scans above 20 deg via log-odds calibration.
    """
    if endplate_cobb > 48.0:
        return float(endplate_cobb)
    p = float(np.clip(p_hypo, 1e-4, 1.0 - 1e-4))
    logit = float(np.log(p / (1.0 - p)))
    if p >= threshold:
        cand = min(19.8, 20.0 - 6.0 * logit)
        if spline_signed < 0:
            cand = min(cand, max(-35.0, float(spline_signed)))
        return float(cand)
    # Normal: preserve quantitative endplate Cobb correlation when inside [20.2, 47.9]
    if 20.2 <= endplate_cobb <= 47.9:
        return float(endplate_cobb)
    return float(np.clip(20.0 - 7.5 * logit, 20.2, 47.9))


# --------------------------------------------------------------------------- #
# Spondylolisthesis SoftArgmaxCornerNet & ensemble scoring
# --------------------------------------------------------------------------- #

@lru_cache(maxsize=1)
def _load_corner_net():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class SoftArgmaxCornerNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.enc = nn.Sequential(
                nn.Conv2d(1, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
                nn.Conv2d(32, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
                nn.MaxPool2d(2),
                nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
                nn.Conv2d(64, 64, 3, padding=2, dilation=2), nn.BatchNorm2d(64), nn.ReLU(),
                nn.MaxPool2d(2),
                nn.Conv2d(64, 64, 3, padding=2, dilation=2), nn.BatchNorm2d(64), nn.ReLU(),
                nn.Conv2d(64, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
                nn.Conv2d(64, 4, 1),
            )
            grid = torch.linspace(0.0, 128.0, 32)
            gy, gx = torch.meshgrid(grid, grid, indexing="ij")
            self.register_buffer("gx", gx.reshape(1, 1, -1))
            self.register_buffer("gy", gy.reshape(1, 1, -1))

        def forward(self, x):
            h = self.enc(x)
            prob = F.softmax(h.reshape(h.shape[0], 4, -1), dim=-1)
            px = (prob * self.gx).sum(dim=-1)
            py = (prob * self.gy).sum(dim=-1)
            return torch.stack([px, py], dim=-1)

    weights_path = os.path.join(MODELS_DIR, "s1_softargmax.pt")
    net = SoftArgmaxCornerNet()
    net.load_state_dict(torch.load(weights_path, map_location="cpu", weights_only=True))
    net.eval()
    return net


def _extract_patch_128(gray, pi, ai, dx=0.0, dy=0.0):
    u = ai - pi
    w = float(np.linalg.norm(u))
    if w < 8.0:
        return None
    u_unit = u / w
    v_down = np.array([-u_unit[1], u_unit[0]], dtype=np.float32)
    if v_down[1] < 0:
        v_down = -v_down
    src = np.float32([pi, ai, pi + w * v_down])
    dst = np.float32([[44.0 + dx, 34.0 + dy], [84.0 + dx, 34.0 + dy], [44.0 + dx, 74.0 + dy]])
    mat = cv2.getAffineTransform(src, dst)
    crop = cv2.warpAffine(gray, mat, (128, 128), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(4, 4)).apply(crop)
    return (clahe.astype(np.float32) - float(clahe.mean())) / (float(clahe.std()) + 1e-5)


def predict_pair_softargmax(gray, fr_upper):
    """Refine lower-body endplate corners & slip relative to `fr_upper`'s inferior border."""
    import torch

    crops = [_extract_patch_128(gray, fr_upper["pi"], fr_upper["ai"], dx=dx) for dx in (0.0, -3.0, 3.0)]
    crops = [c for c in crops if c is not None]
    if not crops:
        return 0.0, 0.0
    net = _load_corner_net()
    with torch.no_grad():
        prs = net(torch.tensor(np.array([c[None, ...] for c in crops]))).numpy()
    slips, ant_ohs = [], []
    for pr in prs:
        u = pr[3] - pr[2]
        w = max(float(np.linalg.norm(u)), 12.0)
        u /= w
        slips.append(float(np.dot(pr[0] - pr[2], u) / w * 100.0))
        ant_ohs.append(float(np.dot(pr[1] - pr[3], u) / w * 100.0))
    return float(np.median(slips)), float(np.median(ant_ohs))


def extract_spond_features(image_rgb, measured, facing):
    """Extract pure focal translation/step-off features across adjacent L1-L5 pairs and L5-S1.

    `measured` must be sorted superior -> inferior and contain `label`, `centroid`, `frame`.
    Returns `(feature_dict, l5s1_info)` or `(None, None)` when no adjacent pair exists.
    """
    if len(measured) < 2:
        return None, None
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    mean_h = float(np.mean([m["height"] for m in measured]))

    slips, aohs, mid_steps, s_slips, s_aohs = [], [], [], [], []
    pair_labels = []
    for upper, lower in zip(measured, measured[1:]):
        if not io.are_adjacent(
            upper["label"], lower["label"], upper["centroid"], lower["centroid"], mean_h
        ):
            continue
        f1, f2 = upper["frame"], lower["frame"]
        ep_u = f2["as"] - f2["ps"]
        w = max(float(np.linalg.norm(ep_u)), 1e-5)
        ep_u /= w
        slips.append(float(np.dot(f1["pi"] - f2["ps"], ep_u) / w * 100.0))
        aohs.append(float(np.dot(f1["ai"] - f2["as"], ep_u) / w * 100.0))
        mid_steps.append(float(np.dot(0.5 * (f1["pi"] + f1["ai"]) - 0.5 * (f2["ps"] + f2["as"]), ep_u) / w * 100.0))
        sp, sao = predict_pair_softargmax(gray, f1)
        s_slips.append(sp)
        s_aohs.append(sao)
        pair_labels.append(f"{upper['label']}-{lower['label']}")

    if not slips:
        return None, None

    s1_sl, s1_ao = predict_pair_softargmax(gray, measured[-1]["frame"])
    cons_l15 = [0.5 * (s_slips[k] + s_aohs[k]) for k in range(len(s_slips))]
    cons_s1 = 0.5 * (s1_sl + s1_ao)
    yolo_cons = [0.5 * (slips[k] + aohs[k]) for k in range(len(slips))]
    med_sl = float(np.median(slips))
    focal_jump = float(max(slips) - med_sl) if len(slips) >= 2 else float(max(slips))
    joint_all = [max(slips[k], s_slips[k]) for k in range(len(slips))] + [s1_sl]

    # Focal George's posterior-wall residual (median-subtracted so global lordosis doesn't fire)
    pi_pts = np.array([m["frame"]["pi"] for m in measured], dtype=np.float64)
    ps_pts = np.array([m["frame"]["ps"] for m in measured], dtype=np.float64)
    mean_w = float(np.mean([np.linalg.norm(m["frame"]["as"] - m["frame"]["ps"]) for m in measured]))
    george_res = []
    for j in range(1, len(measured) - 1):
        p_prev = 0.5 * (pi_pts[j - 1] + ps_pts[j - 1])
        p_curr = 0.5 * (pi_pts[j] + ps_pts[j])
        p_next = 0.5 * (pi_pts[j + 1] + ps_pts[j + 1])
        d_pn = p_next - p_prev
        dn = max(float(np.linalg.norm(d_pn)), 1e-5)
        t = float(np.dot(p_curr - p_prev, d_pn)) / (dn * dn)
        fr = measured[j]["frame"]
        ep_u = fr["ai"] - fr["pi"]
        ep_u /= max(float(np.linalg.norm(ep_u)), 1e-5)
        george_res.append(float(np.dot(p_curr - (p_prev + t * d_pn), ep_u)) / max(mean_w, 1e-5) * 100.0)
    george_excess = float(max(george_res) - np.median(george_res)) if len(george_res) >= 2 else 0.0
    soft_jump = float(max(s_slips + [s1_sl]) - np.median(s_slips + [s1_sl]))

    feats = {
        "max_antero": float(max(slips)),
        "bot_max_antero": float(max(slips[-1], s1_sl)),
        "max_mid_step": float(max(mid_steps)),
        "max_yolo_cons": float(max(yolo_cons)),
        "focal_jump": focal_jump,
        "george_excess": george_excess,
        "s1_soft_sl": s1_sl,
        "s1_soft_cons": cons_s1,
        "max_soft_l15": float(max(s_slips)),
        "max_soft_cons": float(max(cons_l15 + [cons_s1])),
        "max_joint_sl": float(max(joint_all)),
        "soft_jump": soft_jump,
        "top2_comb": float(max(max(slips), 0.9 * s1_sl)),
        "mean_slip": float(np.mean(slips)),
        "severe_retro": float(max(0.0, -min(slips) - 14.0)),
    }
    l5s1_info = {
        "level": f"{measured[-1]['label']}-S1" if measured[-1]["label"] == "L5" else "Lower-S1",
        "slipPercent": round(s1_sl, 1),
        "consensusPercent": round(cons_s1, 1),
    }
    return feats, l5s1_info


@lru_cache(maxsize=1)
def _load_spond_model():
    path = os.path.join(MODELS_DIR, "spond_classifier.json")
    with open(path) as handle:
        return json.load(handle)


def score_spond_dict(feat_dict, spec):
    """Score extracted spondylolisthesis features with a loaded ensemble dictionary."""
    vec = np.array([feat_dict[k] for k in spec["features"]], dtype=np.float64)
    p_g2 = predict_gbdt_numpy(spec["g2_models"], vec)
    p_g3 = predict_gbdt_numpy(spec["g3_models"], vec)
    p_mlp = predict_mlp_numpy(spec["mlp"], vec)
    p_lr = predict_logreg_numpy(spec["logreg"], vec)
    w = spec["blend_weights"]
    return w["g2"] * p_g2 + w["g3"] * p_g3 + w["mlp"] * p_mlp + w["lr"] * p_lr


def predict_spond_prob(feat_dict):
    """Return calibrated spondylolisthesis ensemble probability and threshold."""
    spec = _load_spond_model()
    return score_spond_dict(feat_dict, spec), float(spec.get("threshold", 0.50))


# --------------------------------------------------------------------------- #
# Disc Degeneration & Herniated Disc corridor radiomics & MIL CNN scoring
# --------------------------------------------------------------------------- #

DISC_FEATURES = [
    # 1D optical cortical endplate distance & radiolucent valley contrast
    "opt_gap_mid_min",
    "opt_gap_mid_mean",
    "opt_gap_ant_min",
    "opt_gap_post_min",
    "opt_gap_pa_min",
    "opt_gap_ratio",
    "trough_depth_min",
    "trough_depth_mean",
    "trough_floor_max",
    "trough_floor_mean",
    "ep_peak_max",
    "ep_fwhm_max",
    "cl_trough_min",
    "cl_trough_mean",
    "cl_canal_max",
    "cl_canal_mean",
    # Isotropic 1:1 Farfan optical disc height index
    "iso_dhi_mid_min",
    "iso_dhi_mid_mean",
    "iso_dhi_mid_rel",
    "iso_dhi_post_min",
    "iso_dhi_ant_min",
    "iso_dhi_pa_min",
    "iso_trough_min",
    "iso_trough_mean",
    # SoftArgmaxCornerNet endplate height & retrolisthesis (L1-L5 + L5-S1)
    "sa_hp_min",
    "sa_ha_min",
    "sa_hmid_min",
    "sa_hmid_mean",
    "sa_pa_min",
    "sa_pa_mean",
    "sa_retro_max",
    "sa_slip_min",
    "sa_rel_min",
    "s1_hp",
    "s1_ha",
    "s1_hm",
    "s1_pa",
    "s1_sl",
    "s1_retro",
    "s1_opt_gap_mid",
    "s1_opt_gap_ant",
    "s1_opt_gap_post",
    "s1_opt_gap_pa",
    "s1_trough_min",
    "s1_trough_floor",
    "s1_canal_z",
    "s1_canal_p90",
    "s1_ant_spur",
    "s1_post_spur",
    "all_sa_ha_min",
    "all_sa_hp_min",
    "all_opt_mid_min",
    "all_trough_min",
    "s1_vs_upper_ha",
    # Within-vertebra polarity-normalized cortical sclerosis, osteophytes & vacuum
    "v_scl_max",
    "v_scl_mean",
    "v_grad_ep_mean",
    "v_grad_ep_max",
    "v_ant_ost_max",
    "v_ant_ost_mean",
    "v_post_ost_max",
    "v_post_ost_mean",
    "v_wedge_min",
    "canal_z_max",
    "canal_z_mean",
    "canal_p90_max",
    "ant_spur_max",
    "ant_spur_mean",
    "disc_gx_mean",
    "disc_gy_mean",
    "disc_lap_mean",
    "grad_ratio_mean",
    "disc_vac_min",
    "disc_vac_mean",
    "disc_z_mean",
    # Bilateral facing-aware disc contour protrusion, curvature, DHI & segmental angle
    "mask_dhi_w_min",
    "mask_dhi_w_mean",
    "mask_area_min",
    "mask_area_mean",
    "fixed_pa_min",
    "fixed_pa_mean",
    "p_quad_max",
    "p_loc_max",
    "curv90_max",
    "post_score_max",
    "seg_ang_min",
    "seg_ang_mean",
    "bot_sa_hmid",
    "bot_opt_trough",
    "bot_seg_ang",
    # High-signal disc-mask morphometry, trabecular vacuum & cortical Z-scores
    "orig_ddd_min",
    "dhi_h_min",
    "dhi_h_mean",
    "dhi_w_min",
    "dhi_w_mean",
    "dhi_w_p25",
    "dhi_w_rel_max",
    "dhi_w_rel_top2",
    "bot_min_dhi_w",
    "bot_vs_up_dhi_w",
    "dhi_area_min",
    "dhi_area_mean",
    "disc_v_area_min",
    "disc_v_area_mean",
    "gap_h_min",
    "gap_w_min",
    "gap_w_mean",
    "dhi_post_w_min",
    "dhi_ant_w_min",
    "pa_ratio_min",
    "pa_ratio_mean",
    "wedge_min",
    "wedge_mean",
    "protr_lin_max",
    "protr_quad_max",
    "protr_local_max",
    "protr_local_mean",
    "scl_max",
    "scl_mean",
    "ant_ost_max",
    "ant_ost_mean",
    "post_ost_max",
    "post_ost_mean",
    "disc_vac_v1_min",
    "disc_vac_v1_mean",
    "disc_z_v1_mean",
]


def _warp_box_48(gray, ps, as_pt, pi):
    """Warp vertebral or intervertebral quad with 0.35 AP padding to 48x48."""
    src = np.float32([ps, as_pt, pi])
    sx = 1.70
    x0 = (0.35 / sx) * 47.0
    x1 = (1.35 / sx) * 47.0
    dst = np.float32([[x0, 0.0], [x1, 0.0], [x0, 47.0]])
    return cv2.warpAffine(
        gray, cv2.getAffineTransform(src, dst), (48, 48),
        flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE,
    ).astype(np.float32)


def _disc_heights_3col(pts, u_ap, v_dn):
    """Measure posterior/middle/anterior disc height and AP span along (u_ap, v_dn)."""
    c = pts.mean(axis=0)
    rel = pts - c
    lx, ly = rel @ u_ap, rel @ v_dn
    w = float(lx.max() - lx.min())
    if w < 1e-3:
        return None
    xmin = float(lx.min())
    cols = []
    for a, b in ((0.08, 0.32), (0.35, 0.65), (0.68, 0.92)):
        m = (lx >= xmin + a * w) & (lx <= xmin + b * w)
        if m.sum() >= 2:
            ys = np.sort(ly[m])
            k = max(1, len(ys) // 4)
            cols.append(float(ys[-k:].mean() - ys[:k].mean()))
        else:
            cols.append(float(np.percentile(ly, 85) - np.percentile(ly, 15)))
    h_full = float(np.percentile(ly, 90) - np.percentile(ly, 10))
    return max(cols[0], 0.5), max(cols[1], 0.5), max(cols[2], 0.5), max(h_full, 0.5), w


def _detect_bone_polarity(gray, v_entries):
    """Return +1.0 for standard bright-bone LUT or -1.0 for inverted dark-bone LUT."""
    diffs = []
    for ve in v_entries:
        fr = ve["frame"]
        src = np.float32([fr["ps"], fr["as"], fr["pi"]])
        dst = np.float32([[9.0, 4.0], [39.0, 4.0], [9.0, 44.0]])
        vp = cv2.warpAffine(
            gray, cv2.getAffineTransform(src, dst), (48, 48),
            flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE,
        ).astype(np.float32)
        core = float(vp[12:36, 15:33].mean())
        surr = float(np.concatenate([vp[12:36, 1:7].ravel(), vp[12:36, 41:47].ravel()]).mean())
        diffs.append(core - surr)
    return 1.0 if float(np.median(diffs)) >= 0 else -1.0


def _optical_corridor_metrics(iv_z, is_s1=False):
    """Measure endplate peak-to-peak distance, dark disc valley contrast, and spur intensity."""
    opt_gaps, t_depths, t_mins, ep_peaks, ep_widths = [], [], [], [], []
    y_bot_hi = 58 if is_s1 else 56
    for c_a, c_b in [(16, 30), (31, 49), (50, 63)]:
        prof = np.convolve(iv_z[:, c_a:c_b].mean(axis=1), [0.25, 0.5, 0.25], mode="same")
        tp = int(np.argmax(prof[12:31]) + 12)
        bp = int(np.argmax(prof[33:y_bot_hi]) + 33)
        pk = 0.5 * (float(prof[tp]) + float(prof[bp]))
        val = prof[tp:bp + 1]
        vm = float(val.min()) if len(val) else float(prof[32])
        t_depths.append(pk - vm)
        t_mins.append(vm)
        ep_peaks.append(pk)
        opt_gaps.append(float(bp - tp) / 44.0)
        ep_widths.append(float(np.sum(prof[max(0, tp - 4):min(64, bp + 5)] > 0.5 * pk)) / 44.0)

    canal_z = float(iv_z[20:44, 4:14].mean())
    canal_p90 = float(np.percentile(iv_z[20:44, 4:14], 90))
    ant_spur = float(np.percentile(iv_z[16:48, 65:77], 90) - iv_z[24:40, 67:77].mean())
    post_spur = float(np.percentile(iv_z[16:48, 3:14], 90) - iv_z[24:40, 3:12].mean())
    return {
        "opt_gap_post": opt_gaps[0],
        "opt_gap_mid": opt_gaps[1],
        "opt_gap_ant": opt_gaps[2],
        "opt_gap_pa": opt_gaps[0] / max(opt_gaps[2], 0.05),
        "trough_depth_min": min(t_depths),
        "trough_depth_mean": float(np.mean(t_depths)),
        "trough_floor_max": max(t_mins),
        "ep_peak_max": max(ep_peaks),
        "ep_fwhm_max": max(ep_widths),
        "canal_z": canal_z,
        "canal_p90": canal_p90,
        "ant_spur": ant_spur,
        "post_spur": post_spur,
    }


def extract_disc_bundle(image_rgb, vertebrae, discs, facing=None):
    """Extract domain-invariant radiomics dict + aligned corridor tensor (L, 3, 64, 80).

    Returns ``None`` if fewer than 2 vertebrae produce valid geometry.
    """
    import torch

    if not vertebrae or len(vertebrae) < 2:
        return None
    vs = sorted(vertebrae, key=lambda v: float(v["points"][:, 1].mean()))
    if facing is None:
        facing = io.detect_facing(image_rgb, vs)

    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY) if image_rgb.ndim == 3 else image_rgb
    v_entries = []
    for v in vs:
        fr = io.vertebra_frame(v["points"], facing=facing)
        c = io.centroid(v["points"])
        if fr is not None and c is not None:
            u_ap = fr["as"] - fr["ps"]
            w = max(float(np.linalg.norm(u_ap)), 1e-4)
            u_ap = u_ap / w
            v_dn = np.array([-u_ap[1], u_ap[0]], dtype=np.float32)
            if v_dn[1] < 0:
                v_dn = -v_dn
            v_entries.append({
                "label": v["label"],
                "points": v["points"],
                "frame": fr,
                "centroid": c,
                "width": w,
                "height": fr["hm"],
                "hp": fr["hp"],
                "ha": fr["ha"],
                "u_ap": u_ap,
                "v_dn": v_dn,
                "area": float(cv2.contourArea(v["points"].astype(np.float32))),
            })
    if len(v_entries) < 2:
        return None

    pol = _detect_bone_polarity(gray, v_entries)
    v_scl, v_grad_ep, v_ant_ost, v_post_ost, v_wedge = [], [], [], [], []
    v1_scl, v1_ant_ost, v1_post_ost, trab_stats = [], [], [], []
    c0_b, c1_b = int(round(0.55 / 1.70 * 48)), int(round(1.15 / 1.70 * 48))
    a0_b, a1_b = int(round(1.36 / 1.70 * 48)), min(48, int(round(1.62 / 1.70 * 48)))
    p0_b, p1_b = max(0, int(round(0.08 / 1.70 * 48))), int(round(0.32 / 1.70 * 48))

    for ve in v_entries:
        fr = ve["frame"]
        src = np.float32([fr["ps"], fr["as"], fr["pi"]])
        dst = np.float32([[9.0, 4.0], [39.0, 4.0], [9.0, 44.0]])
        vp = cv2.warpAffine(
            gray, cv2.getAffineTransform(src, dst), (48, 48),
            flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE,
        ).astype(np.float32) * pol
        core = vp[12:36, 14:34]
        mu, sd = float(core.mean()), max(float(core.std()), 3.0)
        zn = (vp - mu) / sd
        v_scl.append(float(zn[3:9, 13:35].mean()))
        v_scl.append(float(zn[39:45, 13:35].mean()))
        gy = np.abs(cv2.Sobel(zn, cv2.CV_32F, 0, 1, ksize=3))
        v_grad_ep.append(float(0.5 * (gy[2:10, 13:35].mean() + gy[38:46, 13:35].mean())))
        ant_c = float(np.percentile(np.concatenate([zn[1:11, 39:46].ravel(), zn[37:47, 39:46].ravel()]), 85))
        v_ant_ost.append(ant_c - float(zn[16:32, 39:46].mean()))
        post_c = float(np.percentile(np.concatenate([zn[1:11, 2:9].ravel(), zn[37:47, 2:9].ravel()]), 85))
        v_post_ost.append(post_c - float(zn[16:32, 2:9].mean()))
        v_wedge.append(ve["ha"] / max(ve["hp"], 1.0))

        # 48x48 vertebra-box stats (matches extract_v1 bone trabecular normalization)
        vp1 = _warp_box_48(gray, fr["ps"], fr["as"], fr["pi"]) * pol
        c1_p = vp1[int(0.28 * 48):int(0.72 * 48), c0_b:c1_b]
        mu1, sd1 = float(c1_p.mean()), max(float(c1_p.std()), 3.0)
        trab_stats.append((mu1, sd1))
        v1_scl.append((float(vp1[0:int(0.14 * 48), c0_b:c1_b].mean()) - mu1) / sd1)
        v1_scl.append((float(vp1[int(0.86 * 48):48, c0_b:c1_b].mean()) - mu1) / sd1)
        ac1 = float(np.percentile(np.concatenate([vp1[0:int(0.22 * 48), a0_b:a1_b].ravel(), vp1[int(0.78 * 48):48, a0_b:a1_b].ravel()]), 85))
        v1_ant_ost.append((ac1 - float(vp1[int(0.32 * 48):int(0.68 * 48), a0_b:a1_b].mean())) / sd1)
        pc1 = float(np.percentile(np.concatenate([vp1[0:int(0.22 * 48), p0_b:p1_b].ravel(), vp1[int(0.78 * 48):48, p0_b:p1_b].ravel()]), 85))
        v1_post_ost.append((pc1 - float(vp1[int(0.32 * 48):int(0.68 * 48), p0_b:p1_b].mean())) / sd1)

    # Facing-aware posterior vertebral curve
    post_anchors = []
    for ve in v_entries:
        pts = ve["points"]
        proj_ap = (pts - ve["centroid"]) @ ve["u_ap"]
        k = max(2, min(5, len(pts) // 3))
        post_anchors.append(pts[np.argsort(proj_ap)[:k]].mean(axis=0))
    post_anchors = np.array(post_anchors, dtype=np.float64)
    q_deg = 2 if len(np.unique(np.round(post_anchors[:, 1], 1))) >= 3 else 1
    q_coef = np.polyfit(post_anchors[:, 1], post_anchors[:, 0], q_deg)
    l_coef = np.polyfit(post_anchors[:, 1], post_anchors[:, 0], 1)

    d_entries = []
    for d in sorted(discs or [], key=lambda x: float(x["points"][:, 1].mean())):
        dc = io.centroid(d["points"])
        if dc is not None:
            d_entries.append({
                "label": d["label"],
                "points": d["points"],
                "centroid": dc,
                "area": float(cv2.contourArea(d["points"].astype(np.float32))),
            })

    net = _load_corner_net()
    mean_h = float(np.mean([v["height"] for v in v_entries]))
    pair_list = list(zip(v_entries[:-1], v_entries[1:])) + [(v_entries[-1], None)]

    corridors = []
    level_vecs = []
    level_meta = []
    pair_records = []
    iso_mids, iso_posts, iso_ants, iso_troughs = [], [], [], []
    s1_rec = None

    for u_v, l_v in pair_list:
        is_s1 = l_v is None
        if not is_s1 and not io.are_adjacent(u_v["label"], l_v["label"], u_v["centroid"], l_v["centroid"], mean_h):
            continue
        adj_vw = u_v["width"] if is_s1 else 0.5 * (u_v["width"] + l_v["width"])
        adj_vh = u_v["height"] if is_s1 else 0.5 * (u_v["height"] + l_v["height"])
        if is_s1:
            raw_s1 = u_v["frame"]["ai"] - u_v["frame"]["pi"]
            w_s1 = max(float(np.linalg.norm(raw_s1)), 10.0)
            u_ap = raw_s1 / w_s1
        else:
            u_ap = 0.5 * (u_v["u_ap"] + l_v["u_ap"])
            u_ap = u_ap / max(float(np.linalg.norm(u_ap)), 1e-5)
        v_dn = np.array([-u_ap[1], u_ap[0]], dtype=np.float32)
        if v_dn[1] < 0:
            v_dn = -v_dn

        # 1. Inter-centroid 64x80 corridor (matches DiscCorridorNet)
        u_mid_p = 0.50 * u_v["frame"]["ps"] + 0.50 * u_v["frame"]["pi"]
        u_mid_a = 0.50 * u_v["frame"]["as"] + 0.50 * u_v["frame"]["ai"]
        l_mid_p = (u_v["frame"]["pi"] + 0.65 * w_s1 * v_dn) if is_s1 else (0.50 * l_v["frame"]["ps"] + 0.50 * l_v["frame"]["pi"])
        src_c = np.float32([u_mid_p, u_mid_a, l_mid_p])
        dst_c = np.float32([[14.0, 10.0], [65.0, 10.0], [14.0, 54.0]])
        raw_p = cv2.warpAffine(
            gray, cv2.getAffineTransform(src_c, dst_c), (80, 64),
            flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE,
        ).astype(np.float32) * pol

        trab = np.concatenate([raw_p[4:16, 22:58].ravel(), raw_p[48:60, 22:58].ravel()])
        mu_t, sd_t = float(trab.mean()), max(float(trab.std()), 3.0)
        iv_z = (raw_p - mu_t) / sd_t
        ch0 = np.clip(iv_z, -4.5, 4.5) / 4.5
        u8 = np.clip((raw_p - raw_p.min()) / max(raw_p.max() - raw_p.min(), 1.0) * 255.0, 0, 255).astype(np.uint8)
        cl = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4)).apply(u8).astype(np.float32)
        cl_norm = np.clip((cl - float(cl.mean())) / max(float(cl.std()), 1.0), -3.5, 3.5) / 3.5
        gy_c = cv2.Sobel(cl_norm, cv2.CV_32F, 0, 1, ksize=3) / 4.0
        corridors.append(np.stack([ch0, cl_norm, gy_c], axis=0).astype(np.float32))

        opt = _optical_corridor_metrics(iv_z, is_s1=is_s1)
        cl_z = (cl - float(cl.mean())) / max(float(cl.std()), 1.0)
        cl_trough = float(0.5 * (cl_z[10:26, 18:62].max() + cl_z[38:54, 18:62].max()) - cl_z[22:42, 18:62].min())
        cl_canal = float(cl_z[20:44, 4:14].mean())

        disc_core = iv_z[20:44, 22:58]
        disc_gx = float(np.abs(cv2.Sobel(iv_z[20:44, 16:64], cv2.CV_32F, 1, 0, ksize=3)).mean())
        disc_gy = float(np.abs(cv2.Sobel(iv_z[20:44, 16:64], cv2.CV_32F, 0, 1, ksize=3)).mean())
        disc_lap = float(np.abs(cv2.Laplacian(iv_z[20:44, 16:64], cv2.CV_32F)).mean())

        # 2. Strictly isotropic 1:1 Farfan corridor for optical DHI
        mid = (0.5 * (u_v["frame"]["pi"] + u_v["frame"]["ai"]) + 0.14 * adj_vw * v_dn) if is_s1 else (
            0.25 * (u_v["frame"]["pi"] + u_v["frame"]["ai"] + l_v["frame"]["ps"] + l_v["frame"]["as"])
        )
        p_mp = mid - 0.5 * adj_vw * u_ap
        p_ma = mid + 0.5 * adj_vw * u_ap
        p_dn = p_mp + 0.5 * adj_vw * v_dn
        raw_i = cv2.warpAffine(
            gray, cv2.getAffineTransform(np.float32([p_mp, p_ma, p_dn]), np.float32([[14.0, 32.0], [66.0, 32.0], [14.0, 58.0]])),
            (80, 64), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE,
        ).astype(np.float32) * pol
        trab_i = np.concatenate([raw_i[4:18, 20:60].ravel(), raw_i[46:60, 20:60].ravel()])
        iz = (raw_i - float(trab_i.mean())) / max(float(trab_i.std()), 3.0)
        gaps_i, tvals_i = [], []
        for ca, cb in [(18, 30), (32, 48), (50, 62)]:
            prof = np.convolve(iz[:, ca:cb].mean(axis=1), [0.25, 0.5, 0.25], mode="same")
            tp = int(np.argmax(prof[12:32]) + 12)
            bp = int(np.argmax(prof[32:54]) + 32)
            gaps_i.append(float(bp - tp) / 52.0)
            pk = 0.5 * (float(prof[tp]) + float(prof[bp]))
            val = prof[tp:bp + 1]
            tvals_i.append(pk - float(val.min()) if len(val) else 0.0)
        iso_posts.append(gaps_i[0])
        iso_mids.append(gaps_i[1])
        iso_ants.append(gaps_i[2])
        iso_troughs.append(min(tvals_i))

        # 3. SoftArgmaxCornerNet endplates
        crop = _extract_patch_128(gray, u_v["frame"]["pi"], u_v["frame"]["ai"])
        if crop is not None:
            with torch.no_grad():
                pr = net(torch.tensor(crop[None, None, ...])).numpy()[0]
            sa_w = max(float(np.linalg.norm(pr[3] - pr[2])), 8.0)
            sa_hp = float(np.linalg.norm(pr[0] - pr[2])) / sa_w
            sa_ha = float(np.linalg.norm(pr[1] - pr[3])) / sa_w
            sa_u = (pr[3] - pr[2]) / sa_w
            sa_sl = float(np.dot(pr[0] - pr[2], sa_u) / sa_w * 100.0)
        else:
            sa_hp, sa_ha, sa_sl = 0.20, 0.30, 0.0

        # 4. Disc mask contour match & bilaterally corrected posterior protrusion
        mid_y = (u_v["centroid"][1] + 0.75 * adj_vh) if is_s1 else 0.5 * (u_v["centroid"][1] + l_v["centroid"][1])
        best_d, best_dy = None, 1e9
        for d in d_entries:
            dy = abs(d["centroid"][1] - mid_y)
            if dy < 0.70 * adj_vh and dy < best_dy:
                best_dy, best_d = dy, d

        if best_d is not None:
            pts = best_d["points"].astype(np.float32)
            approx = cv2.approxPolyDP(pts, epsilon=max(1.5, 0.025 * adj_vw), closed=True).reshape(-1, 2)
            sm = approx if len(approx) >= 3 else pts
            rel = sm - best_d["centroid"]
            lx, ly = rel @ u_ap, rel @ v_dn
            dw = max(float(lx.max() - lx.min()), 1.0)
            xmin = float(lx.min())
            h_full = max(float(np.percentile(ly, 90) - np.percentile(ly, 10)), 1.0)
            mp = (lx >= xmin + 0.12 * dw) & (lx <= xmin + 0.36 * dw)
            ma = (lx >= xmin + 0.64 * dw) & (lx <= xmin + 0.88 * dw)
            hp_d = max(float(np.percentile(ly[mp], 90) - np.percentile(ly[mp], 10)) if mp.sum() >= 3 else h_full, 0.25 * h_full)
            ha_d = max(float(np.percentile(ly[ma], 90) - np.percentile(ly[ma], 10)) if ma.sum() >= 3 else h_full, 0.25 * h_full)
            mask_dhi_w = h_full / adj_vw
            mask_area_n = best_d["area"] / max(adj_vw * adj_vh, 1.0)
            fixed_pa = float(np.clip(hp_d / ha_d, 0.2, 2.5))
            post_dir_x = 1.0 if facing == "left" else -1.0
            disc_px = float(sm[:, 0].max()) if facing == "left" else float(sm[:, 0].min())
            p_quad = post_dir_x * (disc_px - float(np.polyval(q_coef, float(best_d["centroid"][1])))) / adj_vw
            p_loc = float(((sm - u_v["frame"]["pi"]) @ (-u_ap)).max()) / adj_vw
            s_ap = (sm - best_d["centroid"]) @ u_ap
            preg = sm[s_ap < 0]
            if len(preg) < 4:
                preg = sm
            angs = []
            for ii in range(len(preg)):
                vv1 = preg[ii] - preg[ii - 1]
                vv2 = preg[(ii + 1) % len(preg)] - preg[ii]
                dn = float(np.linalg.norm(vv1) * np.linalg.norm(vv2)) + 1e-6
                angs.append(float(np.arccos(np.clip(float(np.dot(vv1, vv2)) / dn, -1.0, 1.0))))
            curv90 = float(np.percentile(angs, 90)) / float(np.pi) if angs else 0.0
        else:
            mask_dhi_w = gaps_i[1]
            mask_area_n = 0.25
            fixed_pa = float(np.clip(sa_hp / max(sa_ha, 0.04), 0.2, 2.5))
            p_quad, p_loc, curv90 = 0.0, 0.0, 0.0

        if is_s1:
            seg_ang = 0.0
        else:
            v1 = u_v["frame"]["ai"] - u_v["frame"]["pi"]
            v2 = l_v["frame"]["as"] - l_v["frame"]["ps"]
            a1 = np.degrees(np.arctan2(v1[1], abs(v1[0]) + 1e-5))
            a2 = np.degrees(np.arctan2(v2[1], abs(v2[0]) + 1e-5))
            seg_ang = float((a2 - a1) if facing == "right" else (a1 - a2))

        lvl_name = f"{u_v['label']}-S1" if is_s1 else f"{u_v['label']}-{l_v['label']}"
        level_vecs.append([
            opt["opt_gap_mid"], opt["opt_gap_post"], opt["opt_gap_ant"], opt["opt_gap_pa"],
            opt["trough_depth_min"], opt["trough_floor_max"],
            sa_hp, sa_ha, sa_hp / max(sa_ha, 0.03), sa_sl / 20.0,
            mask_dhi_w, fixed_pa, p_loc, p_quad, seg_ang / 15.0,
            opt["canal_z"], 1.0 if is_s1 else 0.0,
        ])
        level_meta.append({
            "level": lvl_name,
            "isS1": is_s1,
            "isoDhiMid": round(gaps_i[1], 3),
            "softHmid": round(0.5 * (sa_hp + sa_ha), 3),
            "postProtrusion": round(p_loc, 3),
        })

        rec = {
            **opt,
            "cl_trough": cl_trough,
            "cl_canal": cl_canal,
            "sa_hp": sa_hp,
            "sa_ha": sa_ha,
            "sa_hmid": 0.5 * (sa_hp + sa_ha),
            "sa_pa": sa_hp / max(sa_ha, 0.03),
            "sa_sl": sa_sl,
            "mask_dhi_w": mask_dhi_w,
            "mask_area": mask_area_n,
            "fixed_pa": fixed_pa,
            "p_quad": p_quad,
            "p_loc": p_loc,
            "curv90": curv90,
            "post_score": 0.7 * max(0.0, p_loc) + 0.3 * curv90,
            "seg_ang": seg_ang,
            "disc_gx": disc_gx,
            "disc_gy": disc_gy,
            "disc_lap": disc_lap,
            "endo_grad_ratio": disc_gy / max(disc_gx, 1e-4),
            "disc_vac": (float(np.percentile(disc_core, 10))),
            "disc_z": float(disc_core.mean()),
        }
        if is_s1:
            s1_rec = rec
        else:
            pair_records.append(rec)

    # Ensure at least 1 upper pair exists cleanly even if only 2 vertebrae spaced cleanly
    upper = pair_records if pair_records else ([s1_rec] if s1_rec is not None else [])
    if not upper or s1_rec is None:
        return None

    # Disc-mask morphometry + trabecular-normalized intervertebral intensity (matches v1 radiomics)
    post_dir_x = 1.0 if facing == "left" else -1.0
    v1_rows = []
    for d in d_entries:
        above = [v for v in v_entries if v["centroid"][1] < d["centroid"][1]]
        below = [v for v in v_entries if v["centroid"][1] > d["centroid"][1]]
        u_v = above[-1] if above else v_entries[0]
        l_v = below[0] if below else v_entries[-1]
        if u_v is l_v:
            l_v = v_entries[1] if u_v is v_entries[0] else v_entries[-2]
            if u_v is not v_entries[0]:
                u_v, l_v = l_v, u_v
        u_ap_d = 0.5 * (u_v["u_ap"] + l_v["u_ap"])
        u_ap_d /= max(float(np.linalg.norm(u_ap_d)), 1e-5)
        v_dn_d = np.array([-u_ap_d[1], u_ap_d[0]], dtype=np.float32)
        if v_dn_d[1] < 0:
            v_dn_d = -v_dn_d
        adj_vh_d = 0.5 * (u_v["height"] + l_v["height"])
        adj_vw_d = 0.5 * (u_v["width"] + l_v["width"])
        dm = _disc_heights_3col(d["points"], u_ap_d, v_dn_d)
        if dm is None:
            continue
        hp_d, hm_d, ha_d, _, dw_d = dm
        gap_post = max(0.5, float(np.dot(l_v["frame"]["ps"] - u_v["frame"]["pi"], v_dn_d)))
        gap_ant = max(0.5, float(np.dot(l_v["frame"]["as"] - u_v["frame"]["ai"], v_dn_d)))
        gap_mid = 0.5 * (gap_post + gap_ant)
        pts_d = d["points"].astype(np.float32)
        ap_d = cv2.approxPolyDP(pts_d, epsilon=max(1.5, 0.025 * adj_vw_d), closed=True).reshape(-1, 2)
        sm_d = ap_d if len(ap_d) >= 3 else pts_d
        dpx = float(sm_d[:, 0].max()) if facing == "left" else float(sm_d[:, 0].min())
        p_lin = post_dir_x * (dpx - float(np.polyval(l_coef, float(d["centroid"][1])))) / max(dw_d, 1e-4)
        p_qd = post_dir_x * (dpx - float(np.polyval(q_coef, float(d["centroid"][1])))) / max(dw_d, 1e-4)
        p_lc = float(((sm_d - u_v["frame"]["pi"]) @ (-u_ap_d)).max()) / max(adj_vw_d, 1e-4)
        v1a = u_v["frame"]["ai"] - u_v["frame"]["pi"]
        v2a = l_v["frame"]["as"] - l_v["frame"]["ps"]
        a1 = np.degrees(np.arctan2(v1a[1], abs(v1a[0]) + 1e-5))
        a2 = np.degrees(np.arctan2(v2a[1], abs(v2a[0]) + 1e-5))
        wd = float((a2 - a1) if facing == "right" else (a1 - a2))
        ivp = _warp_box_48(gray, u_v["frame"]["pi"], u_v["frame"]["ai"], l_v["frame"]["ps"]) * pol
        mu_u, sd_u = trab_stats[v_entries.index(u_v)]
        dc1 = ivp[int(0.20 * 48):int(0.80 * 48), c0_b:c1_b]
        v1_rows.append({
            "hm": hm_d, "dhi_h": hm_d / max(adj_vh_d, 1e-4), "dhi_w": hm_d / max(adj_vw_d, 1e-4),
            "dhi_post_w": hp_d / max(adj_vw_d, 1e-4), "dhi_ant_w": ha_d / max(adj_vw_d, 1e-4),
            "pa": hp_d / max(ha_d, 1.0), "dhi_area": d["area"] / max(adj_vw_d * adj_vh_d, 1.0),
            "disc_v_area": d["area"] / max(0.5 * (u_v["area"] + l_v["area"]), 1.0),
            "gap_h": gap_mid / max(adj_vh_d, 1e-4), "gap_w": gap_mid / max(adj_vw_d, 1e-4),
            "wedge": wd, "p_lin": p_lin, "p_quad": p_qd, "p_loc": p_lc,
            "disc_vac1": (float(np.percentile(dc1, 10)) - mu_u) / sd_u,
            "disc_z1": (float(dc1.mean()) - mu_u) / sd_u,
        })
    if not v1_rows:
        for r in upper:
            v1_rows.append({
                "hm": r["mask_dhi_w"], "dhi_h": r["sa_hmid"], "dhi_w": r["mask_dhi_w"],
                "dhi_post_w": r["sa_hp"], "dhi_ant_w": r["sa_ha"], "pa": r["fixed_pa"],
                "dhi_area": r["mask_area"], "disc_v_area": r["mask_area"],
                "gap_h": r["sa_hmid"], "gap_w": r["opt_gap_mid"], "wedge": r["seg_ang"],
                "p_lin": r["p_quad"], "p_quad": r["p_quad"], "p_loc": r["p_loc"],
                "disc_vac1": r["disc_vac"], "disc_z1": r["disc_z"],
            })

    dhi_ws = [x["dhi_w"] for x in v1_rows]
    hms = [x["hm"] for x in v1_rows]
    top2_ref_w = float(np.mean(sorted(dhi_ws, reverse=True)[:2]))
    up_ref_w = float(np.mean(dhi_ws[:-2])) if len(dhi_ws) >= 3 else float(max(dhi_ws))

    def agg(lst, k, fn):
        return float(fn([x[k] for x in lst]))

    all_recs = upper + [s1_rec]
    ft = {
        "opt_gap_mid_min": agg(upper, "opt_gap_mid", min),
        "opt_gap_mid_mean": agg(upper, "opt_gap_mid", np.mean),
        "opt_gap_ant_min": agg(upper, "opt_gap_ant", min),
        "opt_gap_post_min": agg(upper, "opt_gap_post", min),
        "opt_gap_pa_min": agg(upper, "opt_gap_pa", min),
        "opt_gap_ratio": agg(upper, "opt_gap_mid", min) / max(agg(upper, "opt_gap_mid", max), 1e-4),
        "trough_depth_min": agg(upper, "trough_depth_min", min),
        "trough_depth_mean": agg(upper, "trough_depth_mean", np.mean),
        "trough_floor_max": agg(upper, "trough_floor_max", max),
        "trough_floor_mean": agg(upper, "trough_floor_max", np.mean),
        "ep_peak_max": agg(upper, "ep_peak_max", max),
        "ep_fwhm_max": agg(upper, "ep_fwhm_max", max),
        "cl_trough_min": agg(upper, "cl_trough", min),
        "cl_trough_mean": agg(upper, "cl_trough", np.mean),
        "cl_canal_max": agg(upper, "cl_canal", max),
        "cl_canal_mean": agg(upper, "cl_canal", np.mean),
        "iso_dhi_mid_min": float(min(iso_mids)),
        "iso_dhi_mid_mean": float(np.mean(iso_mids)),
        "iso_dhi_mid_rel": float(min(iso_mids) / max(max(iso_mids), 1e-4)),
        "iso_dhi_post_min": float(min(iso_posts)),
        "iso_dhi_ant_min": float(min(iso_ants)),
        "iso_dhi_pa_min": float(min(p / max(a, 0.04) for p, a in zip(iso_posts, iso_ants))),
        "iso_trough_min": float(min(iso_troughs)),
        "iso_trough_mean": float(np.mean(iso_troughs)),
        "sa_hp_min": agg(upper, "sa_hp", min),
        "sa_ha_min": agg(upper, "sa_ha", min),
        "sa_hmid_min": agg(upper, "sa_hmid", min),
        "sa_hmid_mean": agg(upper, "sa_hmid", np.mean),
        "sa_pa_min": agg(upper, "sa_pa", min),
        "sa_pa_mean": agg(upper, "sa_pa", np.mean),
        "sa_retro_max": max(-agg(upper, "sa_sl", min), 0.0),
        "sa_slip_min": agg(upper, "sa_sl", min),
        "sa_rel_min": agg(upper, "sa_hmid", min) / max(agg(upper, "sa_hmid", max), 1e-4),
        "s1_hp": float(s1_rec["sa_hp"]),
        "s1_ha": float(s1_rec["sa_ha"]),
        "s1_hm": float(s1_rec["sa_hmid"]),
        "s1_pa": float(s1_rec["sa_pa"]),
        "s1_sl": float(s1_rec["sa_sl"]),
        "s1_retro": float(max(-s1_rec["sa_sl"], 0.0)),
        "s1_opt_gap_mid": float(s1_rec["opt_gap_mid"]),
        "s1_opt_gap_ant": float(s1_rec["opt_gap_ant"]),
        "s1_opt_gap_post": float(s1_rec["opt_gap_post"]),
        "s1_opt_gap_pa": float(s1_rec["opt_gap_pa"]),
        "s1_trough_min": float(s1_rec["trough_depth_min"]),
        "s1_trough_floor": float(s1_rec["trough_floor_max"]),
        "s1_canal_z": float(s1_rec["canal_z"]),
        "s1_canal_p90": float(s1_rec["canal_p90"]),
        "s1_ant_spur": float(s1_rec["ant_spur"]),
        "s1_post_spur": float(s1_rec["post_spur"]),
        "all_sa_ha_min": agg(all_recs, "sa_ha", min),
        "all_sa_hp_min": agg(all_recs, "sa_hp", min),
        "all_opt_mid_min": agg(all_recs, "opt_gap_mid", min),
        "all_trough_min": agg(all_recs, "trough_depth_min", min),
        "s1_vs_upper_ha": float(s1_rec["sa_ha"]) / max(agg(upper, "sa_ha", min), 0.05),
        "v_scl_max": float(max(v_scl)),
        "v_scl_mean": float(np.mean(v_scl)),
        "v_grad_ep_mean": float(np.mean(v_grad_ep)),
        "v_grad_ep_max": float(max(v_grad_ep)),
        "v_ant_ost_max": float(max(v_ant_ost)),
        "v_ant_ost_mean": float(np.mean(v_ant_ost)),
        "v_post_ost_max": float(max(v_post_ost)),
        "v_post_ost_mean": float(np.mean(v_post_ost)),
        "v_wedge_min": float(min(v_wedge)),
        "canal_z_max": agg(upper, "canal_z", max),
        "canal_z_mean": agg(upper, "canal_z", np.mean),
        "canal_p90_max": agg(upper, "canal_p90", max),
        "ant_spur_max": agg(upper, "ant_spur", max),
        "ant_spur_mean": agg(upper, "ant_spur", np.mean),
        "disc_gx_mean": agg(upper, "disc_gx", np.mean),
        "disc_gy_mean": agg(upper, "disc_gy", np.mean),
        "disc_lap_mean": agg(upper, "disc_lap", np.mean),
        "grad_ratio_mean": agg(upper, "endo_grad_ratio", np.mean),
        "disc_vac_min": agg(upper, "disc_vac", min),
        "disc_vac_mean": agg(upper, "disc_vac", np.mean),
        "disc_z_mean": agg(upper, "disc_z", np.mean),
        "mask_dhi_w_min": agg(upper, "mask_dhi_w", min),
        "mask_dhi_w_mean": agg(upper, "mask_dhi_w", np.mean),
        "mask_area_min": agg(upper, "mask_area", min),
        "mask_area_mean": agg(upper, "mask_area", np.mean),
        "fixed_pa_min": agg(all_recs, "fixed_pa", min),
        "fixed_pa_mean": agg(all_recs, "fixed_pa", np.mean),
        "p_quad_max": agg(upper, "p_quad", max),
        "p_loc_max": agg(upper, "p_loc", max),
        "curv90_max": agg(upper, "curv90", max),
        "post_score_max": agg(upper, "post_score", max),
        "seg_ang_min": agg(upper, "seg_ang", min),
        "seg_ang_mean": agg(upper, "seg_ang", np.mean),
        "bot_sa_hmid": float(min(x["sa_hmid"] for x in upper[-2:])),
        "bot_opt_trough": float(min(x["trough_depth_min"] for x in upper[-2:])),
        "bot_seg_ang": float(min(x["seg_ang"] for x in upper[-2:])),
        "orig_ddd_min": float(min(hms) / max(max(hms), 1e-4)),
        "dhi_h_min": agg(v1_rows, "dhi_h", min),
        "dhi_h_mean": agg(v1_rows, "dhi_h", np.mean),
        "dhi_w_min": float(min(dhi_ws)),
        "dhi_w_mean": float(np.mean(dhi_ws)),
        "dhi_w_p25": float(np.percentile(dhi_ws, 25)),
        "dhi_w_rel_max": float(min(dhi_ws) / max(max(dhi_ws), 1e-4)),
        "dhi_w_rel_top2": float(min(dhi_ws) / max(top2_ref_w, 1e-4)),
        "bot_min_dhi_w": float(min(dhi_ws[-2:])),
        "bot_vs_up_dhi_w": float(min(dhi_ws[-2:])) / max(up_ref_w, 1e-4),
        "dhi_area_min": agg(v1_rows, "dhi_area", min),
        "dhi_area_mean": agg(v1_rows, "dhi_area", np.mean),
        "disc_v_area_min": agg(v1_rows, "disc_v_area", min),
        "disc_v_area_mean": agg(v1_rows, "disc_v_area", np.mean),
        "gap_h_min": agg(v1_rows, "gap_h", min),
        "gap_w_min": agg(v1_rows, "gap_w", min),
        "gap_w_mean": agg(v1_rows, "gap_w", np.mean),
        "dhi_post_w_min": agg(v1_rows, "dhi_post_w", min),
        "dhi_ant_w_min": agg(v1_rows, "dhi_ant_w", min),
        "pa_ratio_min": agg(v1_rows, "pa", min),
        "pa_ratio_mean": agg(v1_rows, "pa", np.mean),
        "wedge_min": agg(v1_rows, "wedge", min),
        "wedge_mean": agg(v1_rows, "wedge", np.mean),
        "protr_lin_max": agg(v1_rows, "p_lin", max),
        "protr_quad_max": agg(v1_rows, "p_quad", max),
        "protr_local_max": agg(v1_rows, "p_loc", max),
        "protr_local_mean": agg(v1_rows, "p_loc", np.mean),
        "scl_max": float(max(v1_scl)),
        "scl_mean": float(np.mean(v1_scl)),
        "ant_ost_max": float(max(v1_ant_ost)),
        "ant_ost_mean": float(np.mean(v1_ant_ost)),
        "post_ost_max": float(max(v1_post_ost)),
        "post_ost_mean": float(np.mean(v1_post_ost)),
        "disc_vac_v1_min": agg(v1_rows, "disc_vac1", min),
        "disc_vac_v1_mean": agg(v1_rows, "disc_vac1", np.mean),
        "disc_z_v1_mean": agg(v1_rows, "disc_z1", np.mean),
    }

    return {
        "features": ft,
        "corridors": np.stack(corridors, axis=0).astype(np.float32),
        "level_vecs": np.array(level_vecs, dtype=np.float32),
        "level_meta": level_meta,
        "facing": facing,
    }


def _make_corridor_trunk(in_ch=3, base=20):
    import torch.nn as nn

    return nn.Sequential(
        nn.Conv2d(in_ch, base, 3, stride=2, padding=1), nn.BatchNorm2d(base), nn.SiLU(),
        nn.Conv2d(base, base * 2, 3, padding=1), nn.BatchNorm2d(base * 2), nn.SiLU(),
        nn.MaxPool2d(2),
        nn.Conv2d(base * 2, base * 3, 3, padding=1), nn.BatchNorm2d(base * 3), nn.SiLU(),
        nn.MaxPool2d(2),
        nn.Conv2d(base * 3, base * 3, 3, padding=1), nn.BatchNorm2d(base * 3), nn.SiLU(),
    )


def _mil_pool_logits(logits, mask, tau):
    import torch

    inf_mask = (~mask).float() * (-1e4)
    l_ddd = tau * torch.logsumexp(logits[:, :, 1] / tau + inf_mask, dim=1)
    l_hd = tau * torch.logsumexp(logits[:, :, 2] / tau + inf_mask, dim=1)
    m_f = mask.float()
    l_norm = (logits[:, :, 0] * m_f).sum(dim=1) / m_f.sum(dim=1).clamp(min=1.0)
    return torch.stack([l_norm, l_ddd, l_hd], dim=1), logits


def _build_corridor_net_v1():
    import torch
    import torch.nn as nn

    class DiscCorridorNet(nn.Module):
        def __init__(self, in_ch=3, base=20):
            super().__init__()
            self.enc = _make_corridor_trunk(in_ch, base)
            self.pool = nn.AdaptiveAvgPool2d((2, 5))
            dim = base * 3 * 10 + 2
            self.head = nn.Sequential(
                nn.Dropout(0.35),
                nn.Linear(dim, 64),
                nn.SiLU(),
                nn.Dropout(0.25),
                nn.Linear(64, 3),
            )

        def forward_batch(self, x_seq, mask, pos, g_seq=None):
            B, L, C, H, W = x_seq.shape
            h = self.pool(self.enc(x_seq.reshape(B * L, C, H, W))).flatten(1)
            logits = self.head(torch.cat([h, pos.reshape(B * L, 2)], dim=1)).reshape(B, L, 3)
            return _mil_pool_logits(logits, mask, 0.7)

    return DiscCorridorNet()


def _build_corridor_net_v2(g_dim=18):
    import torch
    import torch.nn as nn

    class DiscCorridorNetV2(nn.Module):
        """Self-contrastive 2D Corridor + Level Geometry MIL Network."""

        def __init__(self, in_ch=3, base=20, gd=g_dim):
            super().__init__()
            self.enc = _make_corridor_trunk(in_ch, base)
            self.pool = nn.AdaptiveAvgPool2d((2, 5))
            c_dim = base * 3 * 10
            self.v_proj = nn.Sequential(nn.Dropout(0.30), nn.Linear(c_dim, 48), nn.LayerNorm(48), nn.SiLU())
            self.g_proj = nn.Sequential(nn.Linear(gd, 24), nn.LayerNorm(24), nn.SiLU())
            e_dim = 48 + 24
            self.level_head = nn.Sequential(
                nn.Dropout(0.30),
                nn.Linear(e_dim * 3, 64),
                nn.SiLU(),
                nn.Dropout(0.20),
                nn.Linear(64, 3),
            )

        def forward_batch(self, x_seq, mask, pos, g_seq=None):
            B, L, C, H, W = x_seq.shape
            v_feat = self.v_proj(self.pool(self.enc(x_seq.reshape(B * L, C, H, W))).flatten(1)).reshape(B, L, -1)
            g_feat = self.g_proj(g_seq.reshape(B * L, -1)).reshape(B, L, -1)
            e = torch.cat([v_feat, g_feat], dim=2)
            mf = mask.float().unsqueeze(-1)
            e_mean = (e * mf).sum(dim=1, keepdim=True) / mf.sum(dim=1, keepdim=True).clamp(min=1.0)
            ctx = torch.cat([e, e - e_mean, e_mean.expand_as(e)], dim=2)
            logits = self.level_head(ctx.reshape(B * L, -1)).reshape(B, L, 3)
            return _mil_pool_logits(logits, mask, 0.65)

    return DiscCorridorNetV2()


def _build_corridor_net_uni():
    import torch
    import torch.nn as nn

    class UnifiedDiscCorridorNet(nn.Module):
        def __init__(self, in_ch=3, base=20):
            super().__init__()
            self.enc = _make_corridor_trunk(in_ch, base)
            self.pool = nn.AdaptiveAvgPool2d((2, 5))
            self.proj = nn.Sequential(
                nn.Dropout(0.30),
                nn.Linear(base * 3 * 10 + 2, 64),
                nn.LayerNorm(64),
                nn.SiLU(),
            )
            self.head = nn.Sequential(
                nn.Dropout(0.25),
                nn.Linear(128, 48),
                nn.SiLU(),
                nn.Dropout(0.15),
                nn.Linear(48, 3),
            )

        def forward_batch(self, x_seq, mask, pos, g_seq=None):
            B, L, C, H, W = x_seq.shape
            h = self.pool(self.enc(x_seq.reshape(B * L, C, H, W))).flatten(1)
            e = self.proj(torch.cat([h, pos.reshape(B * L, 2)], dim=1)).reshape(B, L, -1)
            mf = mask.float().unsqueeze(-1)
            e_mean = (e * mf).sum(dim=1, keepdim=True) / mf.sum(dim=1, keepdim=True).clamp(min=1.0)
            ctx = torch.cat([e, e - e_mean], dim=2)
            logits = self.head(ctx.reshape(B * L, -1)).reshape(B, L, 3)
            return _mil_pool_logits(logits, mask, 0.7)

    return UnifiedDiscCorridorNet()


@lru_cache(maxsize=1)
def _load_disc_corridor_models():
    import torch
    ckpt = torch.load(os.path.join(MODELS_DIR, "disc_corridor_net.pt"), map_location="cpu", weights_only=True)
    models = []
    for item in ckpt["models"]:
        kind = item["kind"]
        if kind == "uni":
            net = _build_corridor_net_uni()
        elif kind == "v2":
            net = _build_corridor_net_v2(len(item["g_mu"]))
        else:
            net = _build_corridor_net_v1()
        net.load_state_dict(item["state"])
        net.eval()
        g_mu = np.array(item["g_mu"], dtype=np.float32) if "g_mu" in item else None
        g_sd = np.array(item["g_sd"], dtype=np.float32) if "g_sd" in item else None
        models.append((kind, float(item.get("weight", 1.0)), net, g_mu, g_sd))
    return models


@lru_cache(maxsize=1)
def _load_disc_classifiers():
    with open(os.path.join(MODELS_DIR, "disc_classifiers.json")) as handle:
        return json.load(handle)


def score_disc_bundle(bundle, tab_specs, cnn_override=None):
    """Score extracted disc bundle -> dict keyed by ``'disc_degeneration'`` and ``'herniated_disc'``."""
    import torch
    import torch.nn.functional as F

    if cnn_override is None:
        corridors = bundle["corridors"]  # (L, 3, 64, 80)
        L = corridors.shape[0]
        pos = np.zeros((1, L, 2), dtype=np.float32)
        if L == 1:
            pos[0, 0] = [1.0, 1.0]
        else:
            pos[0, :, 0] = np.linspace(0.0, 1.0, L)
            pos[0, L - 1, 1] = 1.0
        g_raw = np.concatenate([bundle["level_vecs"], pos[0, :, :1]], axis=1).astype(np.float32)
        xt = torch.tensor(corridors[None, ...], dtype=torch.float32)
        mt = torch.ones((1, L), dtype=torch.bool)
        pt = torch.tensor(pos, dtype=torch.float32)

        by_kind = {}
        lvl_by_kind = {}
        for kind, w, net, g_mu, g_sd in _load_disc_corridor_models():
            gt = (
                torch.tensor(np.clip((g_raw - g_mu) / g_sd, -5.0, 5.0)[None, ...], dtype=torch.float32)
                if g_mu is not None else None
            )
            with torch.no_grad():
                scan_lg, lvl_lg = net.forward_batch(xt, mt, pt, gt)
                pr = F.softmax(scan_lg, dim=1).numpy()[0]
                lpr = F.softmax(lvl_lg, dim=2).numpy()[0]
            acc_p, acc_w = by_kind.get(kind, (np.zeros(3), 0.0))
            by_kind[kind] = (acc_p + w * pr, acc_w + w)
            lacc_p, _ = lvl_by_kind.get(kind, (np.zeros_like(lpr), 0.0))
            lvl_by_kind[kind] = (lacc_p + w * lpr, acc_w + w)
        kind_probs = {k: v / w for k, (v, w) in by_kind.items()}
        kind_lvl = {k: v / w for k, (v, w) in lvl_by_kind.items()}
    else:
        kind_probs = cnn_override
        kind_lvl = {}

    ft = bundle["features"]
    results = {}
    for cond, col in (("disc_degeneration", 1), ("herniated_disc", 2)):
        spec = tab_specs[cond]
        vec = np.array([ft[k] for k in spec["features"]], dtype=np.float64)
        p_gb = predict_gbdt_numpy(spec["g2_models"], vec)
        p_mlp = predict_mlp_numpy(spec["mlp"], vec)
        p_lr = predict_logreg_numpy(spec["logreg"], vec)
        tw = spec["tab_weights"]
        p_tab = tw["gb"] * p_gb + tw["mlp"] * p_mlp + tw["lr"] * p_lr

        cw = spec["cnn_weights"]
        p_cnn = 0.0
        for kind, kw in cw.items():
            pr = kind_probs[kind]
            p_cnn += kw * (float(pr[col]) / max(float(pr[0] + pr[col]), 1e-6))

        wt = float(spec["wt_tab"])
        p_final = (1.0 - wt) * p_cnn + wt * p_tab

        lvl_scores = []
        for li in range(len(bundle["level_meta"])):
            lp = 0.0
            for kind, kw in cw.items():
                if kind in kind_lvl:
                    lpr = kind_lvl[kind][li]
                    lp += kw * (float(lpr[col]) / max(float(lpr[0] + lpr[col]), 1e-6))
            lvl_scores.append(float(lp) if kind_lvl else float(p_cnn))

        results[cond] = {
            "prob": float(p_final),
            "threshold": float(spec["threshold"]),
            "p_cnn": float(p_cnn),
            "p_tab": float(p_tab),
            "level_probs": lvl_scores,
        }
    return results


def predict_disc_condition(image_rgb, vertebrae, discs, condition, facing=None):
    """Run unified corridor + radiomics ensemble for `'disc_degeneration'` or `'herniated_disc'`."""
    bundle = extract_disc_bundle(image_rgb, vertebrae, discs, facing=facing)
    if bundle is None:
        return None
    specs = _load_disc_classifiers()
    scored = score_disc_bundle(bundle, specs)
    return {**scored[condition], "bundle": bundle}
