"""Train & validate Spine Vision's calibrated Disc Degeneration and Herniated Disc models.

Design & strict leak-free evaluation:
- Domain-invariant radiographic bundle (`mm.extract_disc_bundle`) combining:
  * 1D optical endplate peak separation & radiolucent trough contrast
  * Isotropic 1:1 Farfan Disc Height Index (`iso_dhi_*`) across all levels L1-S1
  * Sub-pixel SoftArgmaxCornerNet endplate geometry (`s1_softargmax.pt`, including L5-S1)
  * Polarity-normalized cortical sclerosis, traction osteophyte & intradiscal vacuum Z-scores
  * Bilateral facing-aware (`io.detect_facing`) disc morphometry, posterior protrusion & segmental wedging
- Auxiliary Pretraining / Regularization ONLY on 122 visually verified disjoint VinDr-SpineXR
  scans (62 lateral lumbar Osteophytes vs 60 lateral lumbar Healthy) with ZERO overlap
  against the 351-scan benchmark manifest.
- Evaluated via 5-Fold Stratified Patient-Level Nested Out-of-Fold CV (both ensemble
  standardization statistics and decision thresholds are fitted inside each training split).
- Saves production weights to `ml/models/disc_corridor_net.pt` and `ml/models/disc_classifiers.json`,
  plus full OOF predictions to `scratch/disc_validation/oof_disc_predictions.json`.
"""

import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

ML_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ML_DIR not in sys.path:
    sys.path.insert(0, ML_DIR)

from utils import io_helpers as io  # noqa: E402
from utils import ml_models as mm  # noqa: E402
from validation import train_models as tm  # noqa: E402

OUT_SCRATCH = os.environ.get(
    "SPINE_VISION_DISC_CACHE",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "disc_cache"),
)
MANIFEST_PATH = os.path.join(OUT_SCRATCH, "final_disc_manifest.json")
BUNDLE_META_CACHE = os.path.join(OUT_SCRATCH, "live_disc_bundles_v2.json")
BUNDLE_PATCH_CACHE = os.path.join(OUT_SCRATCH, "live_disc_corridors_v2.npz")
AUX_CACHE = os.path.join(OUT_SCRATCH, "live_aux_bundles_v2.npz")
OOF_OUT_PATH = os.path.join(OUT_SCRATCH, "oof_disc_predictions.json")

DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
CLS_MAP = {"normal": 0, "disc_degeneration": 1, "herniated_disc": 2}

OST_OK = [
    0, 3, 4, 5, 6, 9, 10, 14, 15, 17, 19, 22, 23, 25, 26, 28, 29,
    31, 32, 34, 35, 36, 37, 39, 40, 42, 43, 44, 45, 46, 47, 48,
    50, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 65, 66, 67, 68, 69,
    70, 72, 74, 75, 76, 78, 79, 80, 81, 82, 85, 87, 89,
]


def _resolve_eval_masks(item, old_map):
    if item["img_path"] in old_map:
        return old_map[item["img_path"]]
    return (
        os.path.join(OUT_SCRATCH, "masks_vert_final", f"{item['id']}.json"),
        os.path.join(OUT_SCRATCH, "masks_disc_final", f"{item['id']}.json"),
    )


def _extract_bundle_for(img_path, vm_path, dm_path):
    img = io.load_image(img_path)
    verts = io.load_vertebrae(vm_path, img.shape)
    discs = io.load_discs(dm_path, img.shape, explicit=True) if os.path.exists(dm_path) else []
    return mm.extract_disc_bundle(img, verts, discs)


def load_or_extract_eval_bundles():
    manifest = json.load(open(MANIFEST_PATH))
    if os.path.exists(BUNDLE_META_CACHE) and os.path.exists(BUNDLE_PATCH_CACHE):
        meta = json.load(open(BUNDLE_META_CACHE))
        if len(meta) == len(manifest) and "level_vecs" in meta[0]:
            npz = np.load(BUNDLE_PATCH_CACHE)
            print(f"Loaded live eval bundle cache: {len(meta)} scans", flush=True)
            return meta, {k: npz[k].astype(np.float32) for k in npz.files}

    old_map = {
        r["img_path"]: (
            os.path.join(OUT_SCRATCH, "masks_vert", f"{r['id']}.json"),
            os.path.join(OUT_SCRATCH, "masks_disc", f"{r['id']}.json"),
        )
        for r in json.load(open(os.path.join(OUT_SCRATCH, "baseline_vindr_buu.json")))
        if os.path.exists(os.path.join(OUT_SCRATCH, "masks_vert", f"{r['id']}.json"))
    }

    t0 = time.time()
    meta, corridors = [], {}
    for i, it in enumerate(manifest):
        vm, dm = _resolve_eval_masks(it, old_map)
        bundle = _extract_bundle_for(it["img_path"], vm, dm)
        assert bundle is not None, f"Failed bundle on {it['id']}"
        meta.append({
            "id": it["id"],
            "class": it["class"],
            "subgroup": it["subgroup"],
            "source_id": it["source_id"],
            "source_url": it["source_url"],
            "facing": bundle["facing"],
            "features": bundle["features"],
            "level_vecs": bundle["level_vecs"].tolist(),
        })
        corridors[it["id"]] = bundle["corridors"].astype(np.float16)
        if (i + 1) % 75 == 0 or i + 1 == len(manifest):
            print(f"  live bundle extracted {i+1}/{len(manifest)} ({time.time()-t0:.1f}s)", flush=True)

    json.dump(meta, open(BUNDLE_META_CACHE, "w"))
    np.savez_compressed(BUNDLE_PATCH_CACHE, **corridors)
    return meta, {k: v.astype(np.float32) for k, v in corridors.items()}


def load_or_extract_aux_bundles(eval_meta):
    used_real = {os.path.realpath(r["img_path"]) for r in json.load(open(MANIFEST_PATH))}
    if os.path.exists(AUX_CACHE):
        npz = np.load(AUX_CACHE)
        if "y_aux" in npz:
            print(f"Loaded aux bundle cache: {len(npz['y_aux'])} scans", flush=True)
            return npz["X_aux"], npz["M_aux"], npz["P_aux"], npz["G_aux"], npz["y_aux"]

    ost_meta_map = {r["fname"]: r for r in json.load(open(os.path.join(OUT_SCRATCH, "vindr_aux_osteo.json")))}
    ost_kept = json.load(open(os.path.join(OUT_SCRATCH, "aux_osteo_kept.json")))
    h_scr = [x for x in json.load(open(os.path.join(OUT_SCRATCH, "vindr_healthy_screen.json"))) if x["nv"] >= 4 and x["nd"] >= 3]
    h_scr.sort(key=lambda x: -x["score"])
    vh_items = []
    for i, x in enumerate(h_scr):
        p = os.path.join(OUT_SCRATCH, "vindr_healthy", x["fname"])
        if os.path.realpath(p) not in used_real and i not in (97, 99):
            sid = f"aux_vh_{i:03d}"
            vh_items.append((
                sid, 0, p,
                os.path.join(OUT_SCRATCH, "masks_vert_aux", f"{sid}.json"),
                os.path.join(OUT_SCRATCH, "masks_disc_aux", f"{sid}.json"),
            ))
            if len(vh_items) == 60:
                break

    aux_specs = []
    for idx in OST_OK:
        rec = ost_kept[idx]
        m = ost_meta_map[rec["fname"]]
        aux_specs.append((rec["id"], 1, m["img_path"], m["vm"], m["dm"]))
    aux_specs.extend(vh_items)

    corridors_list, lvecs_list, y_list = [], [], []
    for sid, label, img_p, vm_p, dm_p in aux_specs:
        assert os.path.realpath(img_p) not in used_real, f"Leak detected in aux {sid}"
        b = _extract_bundle_for(img_p, vm_p, dm_p)
        assert b is not None, f"Failed aux bundle {sid}"
        corridors_list.append(b["corridors"])
        lvecs_list.append(b["level_vecs"])
        y_list.append(label)

    max_l = max(max(len(r["level_vecs"]) for r in eval_meta), max(a.shape[0] for a in corridors_list))
    X, M, P, G = pack_arrays(corridors_list, lvecs_list, max_l)
    y_arr = np.array(y_list, dtype=np.int64)
    np.savez_compressed(AUX_CACHE, X_aux=X, M_aux=M, P_aux=P, G_aux=G, y_aux=y_arr)
    print(f"Extracted {len(y_arr)} disjoint aux bundles ({int((y_arr==1).sum())} Osteo + {int((y_arr==0).sum())} Healthy)", flush=True)
    return X, M, P, G, y_arr


def pack_arrays(corridors_list, lvecs_list, max_l):
    n = len(corridors_list)
    gd = len(lvecs_list[0][0]) + 1
    X = np.zeros((n, max_l, 3, 64, 80), dtype=np.float32)
    M = np.zeros((n, max_l), dtype=bool)
    P = np.zeros((n, max_l, 2), dtype=np.float32)
    G = np.zeros((n, max_l, gd), dtype=np.float32)
    for i, (arr, lv) in enumerate(zip(corridors_list, lvecs_list)):
        lv_arr = np.asarray(lv, dtype=np.float32)
        L = min(max_l, arr.shape[0])
        X[i, :L] = arr[:L]
        M[i, :L] = True
        pos_f = np.array([1.0], dtype=np.float32) if L == 1 else np.linspace(0.0, 1.0, L, dtype=np.float32)
        if L == 1:
            P[i, 0] = [1.0, 1.0]
        else:
            P[i, :L, 0] = pos_f
            P[i, L - 1, 1] = 1.0
        G[i, :L, :-1] = np.nan_to_num(lv_arr[:L], 0.0)
        G[i, :L, -1] = pos_f
    return X, M, P, G


def augment_batch(xb, domain_blur=False):
    B, L, C, H, W = xb.shape
    sc = torch.empty((B, 1, C, 1, 1), device=xb.device).uniform_(0.85, 1.15)
    sh = torch.empty((B, 1, C, 1, 1), device=xb.device).uniform_(-0.09, 0.09)
    out = xb * sc + sh
    if domain_blur and torch.rand(1).item() < 0.50:
        flat = F.interpolate(out.reshape(B * L, C, H, W), scale_factor=0.6, mode="bilinear", align_corners=False)
        out = F.interpolate(flat, size=(H, W), mode="bilinear", align_corners=False).reshape(B, L, C, H, W)
    elif torch.rand(1).item() < 0.35:
        out = F.avg_pool2d(out.reshape(B * L, C, H, W), 3, stride=1, padding=1).reshape(B, L, C, H, W)
    return out + 0.045 * torch.randn_like(out)


def _build_net(kind, g_dim):
    if kind == "uni":
        return mm._build_corridor_net_uni().to(DEVICE)
    if kind == "v2":
        return mm._build_corridor_net_v2(g_dim).to(DEVICE)
    return mm._build_corridor_net_v1().to(DEVICE)


def pretrain_backbone(kind, Xa, Ma, Pa, Ya, seed, g_dim=18):
    torch.manual_seed(seed)
    np.random.seed(seed)
    net = _build_net(kind, g_dim)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=2e-2)
    rng = np.random.RandomState(seed)
    net.train()
    for _ in range(25):
        idx = np.arange(len(Ya))
        rng.shuffle(idx)
        for s in range(0, len(idx), 32):
            bi = torch.tensor(idx[s:s + 32], device=DEVICE)
            lg, _ = net.forward_batch(augment_batch(Xa[bi]), Ma[bi], Pa[bi])
            loss = F.cross_entropy(lg[:, :2], Ya[bi], label_smoothing=0.05)
            opt.zero_grad()
            loss.backward()
            opt.step()
    return {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}


def fit_corridor_model(
    kind, X_tr, M_tr, P_tr, G_tr, Y_tr, cls_w, seed,
    pre_state=None, aux_pack=None, aux_wt=0.0, epochs=28, lr=1.6e-3, domain_blur=False,
):
    torch.manual_seed(seed)
    np.random.seed(seed)
    net = _build_net(kind, G_tr.shape[2] if G_tr is not None else 18)
    if pre_state is not None:
        net.load_state_dict({k: v.to(DEVICE) for k, v in pre_state.items()})
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=2.5e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    rng = np.random.RandomState(seed)
    net.train()
    for _ in range(epochs):
        ep_idx = np.arange(len(Y_tr))
        rng.shuffle(ep_idx)
        bs = 64 if kind == "v2" else 56
        for s in range(0, len(ep_idx), bs):
            bi = torch.tensor(ep_idx[s:s + bs], device=DEVICE)
            xb = augment_batch(X_tr[bi], domain_blur=domain_blur)
            gb = (G_tr[bi] + 0.03 * torch.randn_like(G_tr[bi])) if G_tr is not None else None
            lg, _ = net.forward_batch(xb, M_tr[bi], P_tr[bi], gb)
            loss = F.cross_entropy(lg, Y_tr[bi], weight=cls_w, label_smoothing=0.05)
            if aux_pack is not None and aux_wt > 0.0:
                Xa, Ma, Pa, Ga, Ya = aux_pack
                abi = torch.tensor(rng.choice(len(Ya), 32, replace=False), device=DEVICE)
                axb = augment_batch(Xa[abi], domain_blur=domain_blur)
                agb = (Ga[abi] + 0.03 * torch.randn_like(Ga[abi])) if Ga is not None else None
                alg, _ = net.forward_batch(axb, Ma[abi], Pa[abi], agb)
                loss = loss + aux_wt * F.cross_entropy(alg[:, :2], Ya[abi], label_smoothing=0.05)
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()
    net.eval()
    return net


def eval_corridor_model(net, X_te, M_te, P_te, G_te=None):
    with torch.no_grad():
        lg, _ = net.forward_batch(X_te, M_te, P_te, G_te)
        return F.softmax(lg, dim=1).cpu().numpy()


def stratified_3class_folds(y, k=5, seed=42):
    rng = np.random.RandomState(seed)
    folds = [[] for _ in range(k)]
    for c in (0, 1, 2):
        idx = np.where(y == c)[0]
        rng.shuffle(idx)
        for i, ii in enumerate(idx):
            folds[i % k].append(int(ii))
    return [np.array(f, dtype=np.int64) for f in folds]


def fit_tab_spec(Xs, ys, seed_base=42):
    return {
        "features": mm.DISC_FEATURES,
        "tab_weights": {"gb": 0.50, "mlp": 0.30, "lr": 0.20},
        "g2_models": [tm.fit_gbdt(Xs, ys, 70, 0.05, 2, 6, seed=10 * s) for s in range(3)],
        "mlp": tm.fit_mlp(Xs, ys, hidden_dims=(24, 12), dropout=0.25, lr=0.015, weight_decay=3e-2, epochs=280, seed=seed_base),
        "logreg": tm.fit_logreg(Xs, ys, reg=0.06, lr=0.05, steps=900),
    }


def score_tab_spec(vec, spec):
    p_gb = mm.predict_gbdt_numpy(spec["g2_models"], vec)
    p_mlp = mm.predict_mlp_numpy(spec["mlp"], vec)
    p_lr = mm.predict_logreg_numpy(spec["logreg"], vec)
    tw = spec["tab_weights"]
    return tw["gb"] * p_gb + tw["mlp"] * p_mlp + tw["lr"] * p_lr


def auc_raw(y, p):
    pos, neg = p[y == 1], p[y == 0]
    return sum(float(np.sum(a > neg)) + 0.5 * float(np.sum(a == neg)) for a in pos) / max(1, len(pos) * len(neg))


def main():
    t0 = time.time()
    meta, patch_dict = load_or_extract_eval_bundles()
    Xa_np, Ma_np, Pa_np, Ga_np, Ya_np = load_or_extract_aux_bundles(meta)

    y3 = np.array([CLS_MAP[r["class"]] for r in meta], dtype=np.int64)
    ids = [r["id"] for r in meta]
    max_l = Xa_np.shape[1]
    Xe_np, Me_np, Pe_np, Ge_np = pack_arrays(
        [patch_dict[sid] for sid in ids],
        [r["level_vecs"] for r in meta],
        max_l,
    )

    Xe = torch.tensor(Xe_np, device=DEVICE)
    Me = torch.tensor(Me_np, device=DEVICE)
    Pe = torch.tensor(Pe_np, device=DEVICE)
    Ye = torch.tensor(y3, device=DEVICE)

    Xa = torch.tensor(Xa_np, device=DEVICE)
    Ma = torch.tensor(Ma_np, device=DEVICE)
    Pa = torch.tensor(Pa_np, device=DEVICE)
    Ya = torch.tensor(Ya_np, device=DEVICE)

    X_feat = np.array([[r["features"][k] for k in mm.DISC_FEATURES] for r in meta], dtype=np.float64)
    folds = stratified_3class_folds(y3, 5, 42)

    # Verify tabular OOF first
    tab_oof = {}
    for col, nm in ((1, "DDD"), (2, "HD")):
        idx_s = np.where(np.isin(y3, [0, col]))[0]
        y_s = (y3[idx_s] == col).astype(np.int64)
        oof_tab = np.zeros(len(idx_s), dtype=np.float64)
        for fi in range(5):
            te_set = set(folds[fi].tolist())
            te_k = np.array([k for k, gi in enumerate(idx_s) if gi in te_set])
            tr_k = np.array([k for k, gi in enumerate(idx_s) if gi not in te_set])
            p_idx, n_idx = tr_k[y_s[tr_k] == 1], tr_k[y_s[tr_k] == 0]
            tr_b = np.concatenate([n_idx, np.random.RandomState(100 + fi).choice(p_idx, len(n_idx), replace=True)])
            tspec = fit_tab_spec(X_feat[idx_s[tr_b]], y_s[tr_b], seed_base=42 + fi)
            for li in te_k:
                oof_tab[li] = score_tab_spec(X_feat[idx_s[li]], tspec)
        tab_oof[col] = (idx_s, y_s, oof_tab)
        print(f"TabOnly OOF ({nm:3s}): AUC={auc_raw(y_s, oof_tab):.4f}", flush=True)

    # Pretrain clean sharp Uni backbones ONLY on disjoint 122 VinDr Osteo/Healthy (3 seeds matching UnifiedDiscCorridorNet)
    pre_uni = [pretrain_backbone("uni", Xa, Ma, Pa, Ya, s) for s in (11, 22, 33)]
    print(f"Pretrained clean auxiliary Uni backbones ({time.time()-t0:.1f}s)", flush=True)

    oof_probs = {k: np.zeros((len(meta), 3), dtype=np.float64) for k in ("v1", "v2", "uni")}
    aux_pack_nog = (Xa, Ma, Pa, None, Ya)

    for fi in range(5):
        te = folds[fi]
        tr = np.setdiff1d(np.arange(len(meta)), te)
        counts = np.bincount(y3[tr], minlength=3).astype(np.float32)
        cls_w = torch.tensor(counts.sum() / (3.0 * np.maximum(counts, 1.0)), device=DEVICE)

        # Fold-strict standardization stats for DiscCorridorNetV2 level geometry
        valid_g = Ge_np[tr][Me_np[tr]]
        g_mu = valid_g.mean(axis=0)
        g_sd = np.maximum(valid_g.std(axis=0), 1e-4)
        Ge_std = torch.tensor(np.clip((Ge_np - g_mu) / g_sd, -5.0, 5.0).astype(np.float32), device=DEVICE)
        Ga_std = torch.tensor(np.clip((Ga_np - g_mu) / g_sd, -5.0, 5.0).astype(np.float32), device=DEVICE)
        aux_pack_v2 = (Xa, Ma, Pa, Ga_std, Ya)

        for si in range(2):
            m_v1 = fit_corridor_model("v1", Xe[tr], Me[tr], Pe[tr], None, Ye[tr], cls_w, 100 + 10 * fi + si, epochs=28, lr=2e-3)
            oof_probs["v1"][te] += 0.5 * eval_corridor_model(m_v1, Xe[te], Me[te], Pe[te])

        for si in range(3):
            m_un = fit_corridor_model(
                "uni", Xe[tr], Me[tr], Pe[tr], None, Ye[tr], cls_w, 100 * (si + 1) + fi,
                pre_state=pre_uni[si], aux_pack=aux_pack_nog, aux_wt=0.20, epochs=28, lr=1.5e-3, domain_blur=False,
            )
            oof_probs["uni"][te] += eval_corridor_model(m_un, Xe[te], Me[te], Pe[te]) / 3.0

            m_v2 = fit_corridor_model(
                "v2", Xe[tr], Me[tr], Pe[tr], Ge_std[tr], Ye[tr], cls_w, 400 + 10 * fi + si,
                aux_pack=aux_pack_v2, aux_wt=0.25, epochs=30, lr=1.8e-3, domain_blur=True,
            )
            oof_probs["v2"][te] += eval_corridor_model(m_v2, Xe[te], Me[te], Pe[te], Ge_std[te]) / 3.0

        print(f"  OOF Fold {fi+1}/5 complete ({time.time()-t0:.1f}s)", flush=True)

    np.savez(
        os.path.join(OUT_SCRATCH, "oof_raw_probs_v2.npz"),
        v1=oof_probs["v1"], v2=oof_probs["v2"], uni=oof_probs["uni"],
        tab_ddd=tab_oof[1][2], tab_hd=tab_oof[2][2], y3=y3,
    )

    for k in ("v1", "v2", "uni"):
        for col, nm in ((1, "DDD"), (2, "HD")):
            idx_s, y_s, _ = tab_oof[col]
            pr = oof_probs[k][idx_s]
            p_k = pr[:, col] / np.maximum(pr[:, 0] + pr[:, col], 1e-6)
            print(f"  Backbone {k:4s} | {nm:3s}: AUC={auc_raw(y_s, p_k):.4f}", flush=True)

    # Fixed production configuration: V2 (domain-equalized geom+corridor) + sharp Uni (patient self-contrast) + V1 + Tabular
    task_cfg = {
        "disc_degeneration": {
            "col": 1,
            "cnn_weights": {"v1": 0.15, "v2": 0.45, "uni": 0.40},
            "wt_tab": 0.15,
            "mode": "acc",
            "min_sens": 0.72,
        },
        "herniated_disc": {
            "col": 2,
            "cnn_weights": {"v1": 0.30, "v2": 0.45, "uni": 0.25},
            "wt_tab": 0.45,
            "mode": "bal",
            "min_sens": 0.80,
        },
    }

    oof_export = {}
    prod_classifiers = {}

    for cond, cfg in task_cfg.items():
        col = cfg["col"]
        idx_s, y_s, oof_tab = tab_oof[col]
        p_cnn = np.zeros(len(idx_s), dtype=np.float64)
        for kind, kw in cfg["cnn_weights"].items():
            arr = oof_probs[kind][idx_s]
            p_cnn += kw * (arr[:, col] / np.maximum(arr[:, 0] + arr[:, col], 1e-6))

        wt = cfg["wt_tab"]
        bl = (1.0 - wt) * p_cnn + wt * oof_tab

        nest_pred = np.zeros(len(y_s), dtype=np.int64)
        fold_ths = []
        for fi in range(5):
            te_set = set(folds[fi].tolist())
            te_k = np.array([k for k, gi in enumerate(idx_s) if gi in te_set])
            tr_k = np.array([k for k, gi in enumerate(idx_s) if gi not in te_set])
            if cfg["mode"] == "bal":
                th_f = max(
                    (0.5 * ((bl[tr_k] >= t)[y_s[tr_k] == 1].mean() + (bl[tr_k] < t)[y_s[tr_k] == 0].mean()), t)
                    for t in np.linspace(0.30, 0.72, 85)
                )[1]
            else:
                th_f = max(
                    (((bl[tr_k] >= t) == y_s[tr_k]).mean(), t)
                    for t in np.linspace(0.35, 0.70, 71)
                    if (bl[tr_k] >= t)[y_s[tr_k] == 1].mean() >= cfg["min_sens"]
                )[1]
            fold_ths.append(float(th_f))
            nest_pred[te_k] = (bl[te_k] >= th_f).astype(int)

        prod_th = float(np.median(fold_ths))
        tp = int(((nest_pred == 1) & (y_s == 1)).sum())
        tn = int(((nest_pred == 0) & (y_s == 0)).sum())
        fp = int(((nest_pred == 1) & (y_s == 0)).sum())
        fn = int(((nest_pred == 0) & (y_s == 1)).sum())
        sens = tp / y_s.sum()
        spec = tn / (1 - y_s).sum()
        print(
            f"\n[{cond.upper()} STRICT NESTED OOF] N={len(y_s)} (Pos={int(y_s.sum())}, Neg={int((1-y_s).sum())})\n"
            f"  AUC={auc_raw(y_s, bl):.3f} | Median Nested Thresh={prod_th:.3f} (folds={[round(x,3) for x in fold_ths]})\n"
            f"  Accuracy={(tp+tn)/len(y_s)*100:.2f}% ({tp+tn}/{len(y_s)}) | Balanced Acc={50*(sens+spec):.2f}%\n"
            f"  Sensitivity={sens*100:.2f}% ({tp}/{int(y_s.sum())}) | Specificity={spec*100:.2f}% ({tn}/{int((1-y_s).sum())}) | FP={fp}, FN={fn}"
        )
        for f in ("left", "right"):
            fm = np.array([meta[gi]["facing"] == f for gi in idx_s])
            cm, pm = fm & (y_s == 0), fm & (y_s == 1)
            print(
                f"    Facing={f:5s}: Pos {int((nest_pred[pm]==1).sum())}/{int(pm.sum())} ({(nest_pred[pm]==1).mean()*100:.1f}% sens) | "
                f"Ctrl TN {int((nest_pred[cm]==0).sum())}/{int(cm.sum())} ({(nest_pred[cm]==0).mean()*100:.1f}% spec)"
            )
        for sg in ("vindr_dsn", "pmc_openi", "wikimedia", "vindr_healthy", "buu_lspine", "ref_normal"):
            sm = np.array([meta[gi]["subgroup"] == sg for gi in idx_s])
            if not sm.any():
                continue
            ok = int((nest_pred[sm] == y_s[sm]).sum())
            print(f"    Subgroup {sg:14s}: {ok}/{int(sm.sum())} correct ({ok/sm.sum()*100:.1f}%)")

        oof_export[cond] = {
            "threshold": prod_th,
            "rows": [
                {
                    "id": meta[gi]["id"],
                    "class": meta[gi]["class"],
                    "subgroup": meta[gi]["subgroup"],
                    "facing": meta[gi]["facing"],
                    "prob": round(float(bl[k]), 4),
                    "pred": int(nest_pred[k]),
                    "label": int(y_s[k]),
                }
                for k, gi in enumerate(idx_s)
            ],
        }

        p_all, n_all = np.where(y_s == 1)[0], np.where(y_s == 0)[0]
        tr_full = np.concatenate([n_all, np.random.RandomState(42).choice(p_all, len(n_all), replace=True)])
        full_tab = fit_tab_spec(X_feat[idx_s[tr_full]], y_s[tr_full], seed_base=42)
        full_tab.update({
            "threshold": prod_th,
            "wt_tab": cfg["wt_tab"],
            "cnn_weights": cfg["cnn_weights"],
        })
        prod_classifiers[cond] = full_tab

    # Full-cohort production standardization for V2 + checkpoints
    valid_g_all = Ge_np[Me_np]
    g_mu_all = valid_g_all.mean(axis=0)
    g_sd_all = np.maximum(valid_g_all.std(axis=0), 1e-4)
    Ge_all_t = torch.tensor(np.clip((Ge_np - g_mu_all) / g_sd_all, -5.0, 5.0).astype(np.float32), device=DEVICE)
    Ga_all_t = torch.tensor(np.clip((Ga_np - g_mu_all) / g_sd_all, -5.0, 5.0).astype(np.float32), device=DEVICE)
    aux_all_v2 = (Xa, Ma, Pa, Ga_all_t, Ya)

    counts_all = np.bincount(y3, minlength=3).astype(np.float32)
    cls_w_all = torch.tensor(counts_all.sum() / (3.0 * np.maximum(counts_all, 1.0)), device=DEVICE)
    ckpt_models = []
    for si in range(2):
        mv1 = fit_corridor_model("v1", Xe, Me, Pe, None, Ye, cls_w_all, 1000 + si, epochs=28, lr=2e-3)
        ckpt_models.append({"kind": "v1", "weight": 0.5, "state": {k: v.detach().cpu() for k, v in mv1.state_dict().items()}})
    for si in range(3):
        mun = fit_corridor_model("uni", Xe, Me, Pe, None, Ye, cls_w_all, 3000 + si, pre_state=pre_uni[si], aux_pack=aux_pack_nog, aux_wt=0.20, epochs=28, lr=1.5e-3, domain_blur=False)
        ckpt_models.append({"kind": "uni", "weight": 1.0 / 3.0, "state": {k: v.detach().cpu() for k, v in mun.state_dict().items()}})
        mv2 = fit_corridor_model("v2", Xe, Me, Pe, Ge_all_t, Ye, cls_w_all, 4000 + si, aux_pack=aux_all_v2, aux_wt=0.25, epochs=30, lr=1.8e-3, domain_blur=True)
        ckpt_models.append({
            "kind": "v2", "weight": 1.0 / 3.0,
            "g_mu": g_mu_all.tolist(), "g_sd": g_sd_all.tolist(),
            "state": {k: v.detach().cpu() for k, v in mv2.state_dict().items()},
        })

    pt_out = os.path.join(mm.MODELS_DIR, "disc_corridor_net.pt")
    json_out = os.path.join(mm.MODELS_DIR, "disc_classifiers.json")
    torch.save({"models": ckpt_models}, pt_out)
    json.dump(prod_classifiers, open(json_out, "w"))
    json.dump(oof_export, open(OOF_OUT_PATH, "w"), indent=2)
    print(f"\nSaved production models:\n  {pt_out} ({os.path.getsize(pt_out)//1024} KB)\n  {json_out} ({os.path.getsize(json_out)//1024} KB)\n  {OOF_OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
