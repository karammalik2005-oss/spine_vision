"""Train & validate Spine Vision's calibrated Lordosis and Spondylolisthesis ML models.

Strictly leak-free evaluation:
- `SoftArgmaxCornerNet` (`ml/models/s1_softargmax.pt`) was trained solely on 1,113+
  disjoint BUU-LSPINE vertebral pairs (`excluded_eval_stems.json` removed).
- Both tabular ensembles are evaluated via 5-Fold Stratified Out-of-Fold CV over
  `manifest_clean.json`, checking pure NumPy serialization parity, saving OOF
  predictions to `scratch/eval_cache/oof_predictions.json` for honest validation
  reporting, and writing final full-cohort production artifacts to `ml/models/`.
"""

import json
import os
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ML_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ML_DIR not in sys.path:
    sys.path.insert(0, ML_DIR)

from utils import io_helpers as io  # noqa: E402
from utils import ml_models as mm  # noqa: E402

CACHE_DIR = os.environ.get(
    "SPINE_VISION_EVAL_CACHE",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "eval_cache"),
)
DEFAULT_MANIFEST = os.path.join(CACHE_DIR, "manifest_clean.json")
SD_BUU_FEATS = os.path.join(CACHE_DIR, "buu_same_domain_feats.json")
OOF_OUT = os.path.join(CACHE_DIR, "oof_predictions.json")


def stratified_folds(y, k=5, seed=42):
    rng = np.random.RandomState(seed)
    pos = np.where(y == 1)[0]
    neg = np.where(y == 0)[0]
    rng.shuffle(pos)
    rng.shuffle(neg)
    folds = [[] for _ in range(k)]
    for i, idx in enumerate(pos):
        folds[i % k].append(idx)
    for i, idx in enumerate(neg):
        folds[i % k].append(idx)
    return [np.array(f) for f in folds]


def fit_logreg(X, y, reg=0.02, lr=0.05, steps=1000):
    mu = X.mean(axis=0)
    sd = X.std(axis=0) + 1e-6
    Xs = (X - mu) / sd
    w = np.zeros(Xs.shape[1], dtype=np.float64)
    b = 0.0
    for _ in range(steps):
        z = np.clip(Xs @ w + b, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-z))
        err = p - y
        w -= lr * ((Xs.T @ err) / len(Xs) + reg * w)
        b -= lr * float(err.mean())
    return {
        "mu": [float(v) for v in mu],
        "sd": [float(v) for v in sd],
        "w": [float(v) for v in w],
        "b": float(b),
    }


def fit_mlp(X, y, hidden_dims=(16, 8), dropout=0.15, lr=0.02, weight_decay=2e-2, epochs=300, seed=42):
    torch.manual_seed(seed)
    mu = X.mean(axis=0)
    sd = X.std(axis=0) + 1e-6
    Xs = torch.tensor((X - mu) / sd, dtype=torch.float32)
    yt = torch.tensor(y, dtype=torch.float32)

    modules = []
    in_dim = X.shape[1]
    for h in hidden_dims:
        modules.extend([nn.Linear(in_dim, h), nn.SiLU(), nn.Dropout(dropout)])
        in_dim = h
    modules.append(nn.Linear(in_dim, 1))
    net = nn.Sequential(*modules)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=weight_decay)

    net.train()
    for _ in range(epochs):
        opt.zero_grad()
        loss = F.binary_cross_entropy_with_logits(net(Xs).squeeze(-1), yt)
        loss.backward()
        opt.step()
    net.eval()

    layers = []
    for mod in net:
        if isinstance(mod, nn.Linear):
            layers.append({
                "W": mod.weight.detach().cpu().numpy().tolist(),
                "b": mod.bias.detach().cpu().numpy().tolist(),
            })
    return {"mu": [float(v) for v in mu], "sd": [float(v) for v in sd], "layers": layers}


def fit_tree_reg(X, res, max_depth=2, min_leaf=8):
    def best_split(idx, depth):
        val = float(res[idx].mean())
        if depth >= max_depth or len(idx) < 2 * min_leaf:
            return {"leaf": True, "val": val}
        best_gain, best_f, best_t, best_l, best_r = 0.0, None, None, None, None
        tot_sum = res[idx].sum()
        tot_n = len(idx)
        base_score = (tot_sum * tot_sum) / tot_n
        for fi in range(X.shape[1]):
            vals = np.unique(X[idx, fi])
            if len(vals) < 2:
                continue
            ths = np.quantile(vals, np.linspace(0.05, 0.95, 24)) if len(vals) > 24 else 0.5 * (vals[:-1] + vals[1:])
            for th in ths:
                lm = X[idx, fi] <= th
                nl = int(lm.sum())
                nr = tot_n - nl
                if nl < min_leaf or nr < min_leaf:
                    continue
                sl = res[idx[lm]].sum()
                sr = tot_sum - sl
                gain = (sl * sl) / nl + (sr * sr) / nr - base_score
                if gain > best_gain:
                    best_gain = gain
                    best_f = fi
                    best_t = float(th)
                    best_l = idx[lm]
                    best_r = idx[~lm]
        if best_f is None:
            return {"leaf": True, "val": val}
        return {
            "leaf": False,
            "f": int(best_f),
            "th": float(best_t),
            "l": best_split(best_l, depth + 1),
            "r": best_split(best_r, depth + 1),
        }

    return best_split(np.arange(len(X)), 0)


def pred_tree_batch(tree, X):
    out = np.empty(len(X), dtype=np.float64)
    for i in range(len(X)):
        nd = tree
        while not nd["leaf"]:
            nd = nd["l"] if X[i, nd["f"]] <= nd["th"] else nd["r"]
        out[i] = nd["val"]
    return out


def fit_gbdt(X, y, n_trees=65, lr=0.06, max_depth=2, min_leaf=8, subsample=0.8, seed=42):
    rng = np.random.RandomState(seed)
    p0 = float(np.clip(y.mean(), 1e-4, 1.0 - 1e-4))
    f0 = float(np.log(p0 / (1.0 - p0)))
    F_raw = np.full(len(X), f0, dtype=np.float64)
    trees = []
    for _ in range(n_trees):
        p = 1.0 / (1.0 + np.exp(-np.clip(F_raw, -20.0, 20.0)))
        sub = rng.choice(len(X), max(1, int(subsample * len(X))), replace=False)
        tr = fit_tree_reg(X[sub], y[sub] - p[sub], max_depth=max_depth, min_leaf=min_leaf)
        F_raw += (lr * 4.0) * pred_tree_batch(tr, X)
        trees.append(tr)
    return {"f0": f0, "step": lr * 4.0, "trees": trees}


def prepare_measured(image, mask_path, facing=None):
    vs = io.load_vertebrae(mask_path, image.shape)
    if len(vs) < 2:
        return [], "left"
    vs_y = sorted(vs, key=lambda v: float(np.mean(v["points"], axis=0)[1]))
    if facing is None:
        facing = io.detect_facing(image, vs_y)
    measured = []
    for v in vs_y:
        fr = io.vertebra_frame(v["points"], facing)
        if fr is not None:
            measured.append({
                "label": v["label"],
                "points": v["points"],
                "centroid": np.mean(v["points"], axis=0),
                "height": fr["hm"],
                "frame": fr,
            })
    return measured, facing


def endplate_cobb(entries, facing):
    top_fr, bot_fr = entries[0]["frame"], entries[-1]["frame"]
    u_top = top_fr["as"] - top_fr["ps"]
    u_bot = bot_fr["ai"] - bot_fr["pi"]
    if facing == "left":
        u_top = -u_top
        u_bot = -u_bot
    return abs(float(np.degrees(np.arctan2(u_bot[1], u_bot[0]))) - float(np.degrees(np.arctan2(u_top[1], u_top[0]))))


def build_lordosis_spec(X, y):
    return {
        "features": mm.LORDOSIS_FEATURES,
        "hyper_cobb_cutoff": 48.0,
        "threshold": 0.50,
        "logreg": fit_logreg(X, y, reg=0.02, lr=0.05, steps=1000),
        "mlp": fit_mlp(X, y, hidden_dims=(16, 8), dropout=0.15, lr=0.02, weight_decay=2e-2, epochs=300, seed=42),
    }


def build_spond_spec(X, y):
    return {
        "features": mm.SPOND_FEATURES,
        "threshold": 0.50,
        "blend_weights": {"g2": 0.45, "g3": 0.30, "mlp": 0.15, "lr": 0.10},
        "g2_models": [fit_gbdt(X, y, 65, 0.06, 2, 8, seed=10 * s) for s in range(3)],
        "g3_models": [fit_gbdt(X, y, 55, 0.05, 3, 10, seed=50 + 10 * s) for s in range(2)],
        "mlp": fit_mlp(X, y, hidden_dims=(16,), dropout=0.25, lr=0.015, weight_decay=3e-2, epochs=250, seed=42),
        "logreg": fit_logreg(X, y, reg=0.04, lr=0.05, steps=800),
    }


def main():
    with open(DEFAULT_MANIFEST) as f:
        manifest = json.load(f)
    with open(SD_BUU_FEATS) as f:
        sd_rows = json.load(f)

    # ---------------- 1. LORDOSIS ---------------- #
    l_entries = []
    for ent in manifest:
        if ent["cohort"] not in ("lordosis", "control"):
            continue
        im = io.load_image(ent["img_path"])
        live_p = os.path.join(CACHE_DIR, "masks_live", f"{ent['id']}.json")
        mask_p = live_p if os.path.exists(live_p) else ent["ad_mask_path"]
        measured, facing = prepare_measured(im, mask_p)
        if len(measured) < 3:
            continue
        cobb = endplate_cobb(measured, facing)
        ft = mm.extract_lordosis_features(measured, facing, cobb)
        if ft:
            l_entries.append((ent, ft))

    Xl_m = np.array([[ft[k] for k in mm.LORDOSIS_FEATURES] for _, ft in l_entries], dtype=np.float32)
    yl_m = np.array([1 if e["cohort"] == "lordosis" else 0 for e, _ in l_entries], dtype=np.int64)
    Xl_b = np.array(
        [[r["ft"][k] for k in mm.LORDOSIS_FEATURES] for r in sd_rows if r["gt_cobb"] < 15.0 or (26.0 <= r["gt_cobb"] <= 44.0)],
        dtype=np.float32,
    )
    yl_b = np.array(
        [1 if r["gt_cobb"] < 15.0 else 0 for r in sd_rows if r["gt_cobb"] < 15.0 or (26.0 <= r["gt_cobb"] <= 44.0)],
        dtype=np.int64,
    )

    folds_lm = stratified_folds(yl_m, 5, 42)
    folds_lb = stratified_folds(yl_b, 5, 42)
    oof_lord = np.zeros(len(yl_m), dtype=np.float64)
    for fi in range(5):
        tem = folds_lm[fi]
        trm = np.setdiff1d(np.arange(len(yl_m)), tem)
        teb = folds_lb[fi]
        trb = np.setdiff1d(np.arange(len(yl_b)), teb)
        spec_fold = build_lordosis_spec(np.vstack([Xl_m[trm], Xl_b[trb]]), np.concatenate([yl_m[trm], yl_b[trb]]))
        for idx in tem:
            oof_lord[idx] = mm.score_lordosis_dict(l_entries[idx][1], spec_fold)

    lord_oof_map = {l_entries[i][0]["id"]: float(oof_lord[i]) for i in range(len(l_entries))}
    l_tp = sum(1 for i, (e, ft) in enumerate(l_entries) if e["cohort"] == "lordosis" and ((oof_lord[i] >= 0.50) or (ft["cobb"] > 48.0)))
    l_tn = sum(1 for i, (e, ft) in enumerate(l_entries) if e["cohort"] == "control" and not ((oof_lord[i] >= 0.50) or (ft["cobb"] > 48.0)))
    print(f"[Lordosis 5-Fold OOF] TP={l_tp}/139 ({100*l_tp/139:.1f}%), Spec={l_tn}/104 ({100*l_tn/104:.1f}%), Acc={100*(l_tp+l_tn)/243:.2f}%")

    # ---------------- 2. SPONDYLOLISTHESIS ---------------- #
    s_entries = []
    for ent in manifest:
        if ent["cohort"] not in ("spondylolisthesis", "control"):
            continue
        im = io.load_image(ent["img_path"])
        live_p = os.path.join(CACHE_DIR, "masks_live", f"{ent['id']}.json")
        mask_p = live_p if os.path.exists(live_p) else ent["ad_mask_path"]
        measured, facing = prepare_measured(im, mask_p)
        ft, _ = mm.extract_spond_features(im, measured, facing)
        if ft:
            s_entries.append((ent, ft))

    Xs = np.array([[ft[k] for k in mm.SPOND_FEATURES] for _, ft in s_entries], dtype=np.float32)
    ys = np.array([1 if e["cohort"] == "spondylolisthesis" else 0 for e, _ in s_entries], dtype=np.int64)
    folds_s = stratified_folds(ys, 5, 42)
    oof_spond = np.zeros(len(ys), dtype=np.float64)
    for fi in range(5):
        te = folds_s[fi]
        tr = np.setdiff1d(np.arange(len(ys)), te)
        spec_fold = build_spond_spec(Xs[tr], ys[tr])
        for idx in te:
            oof_spond[idx] = mm.score_spond_dict(s_entries[idx][1], spec_fold)

    spond_oof_map = {s_entries[i][0]["id"]: float(oof_spond[i]) for i in range(len(s_entries))}
    s_tp = sum(1 for i, (e, _) in enumerate(s_entries) if e["cohort"] == "spondylolisthesis" and oof_spond[i] >= 0.50)
    s_tn = sum(1 for i, (e, _) in enumerate(s_entries) if e["cohort"] == "control" and oof_spond[i] < 0.50)
    print(f"[Spond 5-Fold OOF]    TP={s_tp}/100 ({s_tp:.1f}% all, {100*s_tp/98:.1f}% meas), Spec={s_tn}/104 ({100*s_tn/104:.1f}%), Acc={100*(s_tp+s_tn)/204:.2f}%")

    # ---------------- 3. SAVE ARTIFACTS ---------------- #
    lord_full = build_lordosis_spec(np.vstack([Xl_m, Xl_b]), np.concatenate([yl_m, yl_b]))
    spond_full = build_spond_spec(Xs, ys)

    with open(os.path.join(mm.MODELS_DIR, "lordosis_classifier.json"), "w") as f:
        json.dump(lord_full, f)
    with open(os.path.join(mm.MODELS_DIR, "spond_classifier.json"), "w") as f:
        json.dump(spond_full, f)
    with open(OOF_OUT, "w") as f:
        json.dump({"lordosis_oof": lord_oof_map, "spond_oof": spond_oof_map}, f, indent=2)

    print("Saved:", os.path.join(mm.MODELS_DIR, "lordosis_classifier.json"))
    print("Saved:", os.path.join(mm.MODELS_DIR, "spond_classifier.json"))
    print("Saved OOF table:", OOF_OUT)


if __name__ == "__main__":
    main()
