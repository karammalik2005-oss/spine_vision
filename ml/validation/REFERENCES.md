# Spine Vision — Clinical Validation & Scientific References

This document records the peer-reviewed scientific literature, diagnostic parameter rationale, and documented patient radiograph references used to evaluate and calibrate Spine Vision's three core vertebral geometry modules (`diagnose_lordosis.py`, `diagnose_spondylolisthesis.py`, and `diagnose_compression_fracture.py`).

To reproduce the benchmark results below:

```bash
python ml/validation/run_validation.py
```

Outputs are written to `ml/validation/output/` (including `validation_results.json` and overlay PNGs).

---

## 1. Scientific & Mathematical Basis

### A. Lumbar Lordosis (`ml/scripts/diagnose_lordosis.py`, `ml/utils/ml_models.py`, `ml/models/lordosis_classifier.json`)
- **Measurement method:** Hybrid geometric + ML calibration combining (1) signed outer-endplate Cobb angle (`L1–L5`, using internal `rect_ang` fallback on edge-clipped terminal bodies) with automatic two-stage facing detection (`io_helpers.detect_facing`), and (2) dimensionless **Chen/Harrison centroid-spline curvature features** (`spline_cobb`, `spline_signed`, `max_bow`, `mean_bow`, `mid_bow`, `quad_k`) scored by a trained **Curvature-6 LogReg + SiLU-MLP ensemble** (`lordosis_classifier.json`), plus an explicit **`> 48°` hyperlordosis branch**.
- **Why centroid curvature + ML calibration lifted accuracy (`53.9% -> 84.36%` OOF):** Outer-endplate Cobb alone has low hypolordosis discrimination (`Cohen's d = -0.34`) when degenerative osteophytes or clipped terminal bodies skew L1/L5 endplate slopes, whereas vertebral centroid tangent/bow metrics achieve strong separation (`d = -1.76` to `-1.88`) and generalize monotonically across unseen same-domain `BUU-LSPINE` strata (`<15°` -> `23.5°`, `26–44°` -> `47.5°`, `>48°` -> `60.5°`). Log-odds calibration maps model probability cleanly below `20°` while preserving raw Cobb when in normal `[20.2°, 47.9°]` or hyperlordotic `>48°`.
- **References:**
  1. Chen, Y. L. (1999). *Vertebral centroid measurement of lumbar lordosis compared with the Cobb technique.* **Spine**, 24(17), 1786–1790. (Centroid/Cobb $r = 0.589\text{–}0.772$; centroid ICC `0.903` vs Cobb `0.826`).
  2. Harrison, D. E., et al. (2001). *Radiographic analysis of lumbar lordosis: centroid, Cobb, TRALL, and Harrison posterior tangent methods.* **Spine**, 26(11), E235–E242.
  3. Bernhardt, M., & Bridwell, K. H. (1989). *Segmental analysis of the sagittal plane alignment of the normal thoracic and lumbar spines and thoracolumbar junction.* **Spine**, 14(7), 717–721; and normative L1–L5 alignment literature (normal adult L1–L5 `20°–48°`; global L1–S1 10°–15° higher).
- **Calibrated L1–L5 Bands:**
  - `< 5°`: Severe (flat back / kyphotic reversal)
  - `5°–15°`: Moderate hypolordosis
  - `15°–20°`: Mild hypolordosis
  - `20°–48°`: Normal adult L1–L5 range
  - `48°–58°`: Mild hyperlordosis
  - `58°–72°`: Moderate hyperlordosis
  - `≥ 72°`: Severe hyperlordosis

### B. Spondylolisthesis (`ml/scripts/diagnose_spondylolisthesis.py`, `ml/utils/ml_models.py`, `ml/models/s1_softargmax.pt`, `ml/models/spond_classifier.json`)
- **Measurement method:** Combines three complementary signals:
  1. Local **endplate-frame posterior-wall offset** evaluated at the mid-disc plane across adjacent `L1–L5` pairs (`io_helpers.are_adjacent`, normalized by inferior superior-endplate width).
  2. **`SoftArgmaxCornerNet` (`ml/models/s1_softargmax.pt`):** 2D spatial soft-argmax heatmap network (`128×128` CLAHE disc patches -> `32×32` 4-corner heatmaps) trained solely on `1,113+` **disjoint** `BUU-LSPINE` `L3–S1` pairs (`val S1 slip MAE = 9.25%`), refining `L1–L5` intervertebral slip and directly estimating **`L5–S1` lumbosacral junction alignment** despite YOLO `best.pt` lacking an `S1` class.
  3. **Pure Focal-Translation GBDT/MLP/LogReg Ensemble (`spond_classifier.json`):** Bagged `GBDT (depth 2/3) + SiLU-MLP + LogReg` evaluated at the untuned `0.50` Bayes boundary over `15` strictly focal translation/step-off features (`max_antero`, `bot_max_antero`, `max_mid_step`, `max_yolo_cons`, `focal_jump`, `george_excess`, `s1_soft_sl`, `s1_soft_cons`, `max_soft_l15`, `max_soft_cons`, `max_joint_sl`, `soft_jump`, `top2_comb`, `mean_slip`, `severe_retro`). Global disc height, wedge angle, and crop-count features are strictly excluded so smooth hyperlordosis and vertebral fractures do not false-trigger.
- **References:**
  1. Meyerding, H. W. (1932). *Spondylolisthesis.* **Surgery, Gynecology & Obstetrics**, 54, 371–377. (Classic quartile grading: Grade I `0–25%`, Grade II `25–50%`, Grade III `50–75%`, Grade IV `75–100%`).
  2. Dupuis, P. R., Yong-Hing, K., Cassidy, J. D., & Kirkaldy-Willis, W. H. (1985). *Radiologic diagnosis of degenerative lumbar spinal instability.* **Spine**, 10(3), 262–276; Wiltse & Winter (1983) / George's line posterior cortical alignment criteria.
  3. Klinwichit, P., et al. (2023). *BUU-LSPINE: A Thai open lumbar spine dataset for spondylolisthesis detection.* **Applied Sciences**, 13(15), 8646.
- **Calibrated Direction-Aware Bands:** `< +12%` anterolisthesis / `< 18%` retrolisthesis Normal (with pure-translation ensemble cutoff `0.50`) · `to 25%` G1 (Mild) · `25–50%` G2 (Moderate) · `50–75%` G3 (Severe) · `> 75%` G4 (Severe). Abnormal pairs (or `SoftArgmaxCornerNet`-detected `L5–S1`) take priority over normal pairs when selecting `worstLevel`.

### C. Vertebral Compression Fracture (`ml/scripts/diagnose_compression_fracture.py`, `ml/segment.py :: predict_adaptive`)
- **Measurement method:** Perpendicular column heights — **Anterior (`Ha`)**, **Middle (`Hm`)**, and **Posterior (`Hp`)** — measured along each vertebra's endplate-aligned vertical axis (using inset `[0.10, 0.24]` and `[0.76, 0.90]` measurement bands after bounded `vertebra_frame()` wall-intersection validation and hybrid `detect_facing()`), evaluated against Genant's **20% / 25% / 40%** reduction thresholds using intra-vertebral ratios (`Ha/Hp`, `Hm/Hp`), Eastell column-matched adjacent ratios (`Ha/adj_Ha`, `Hm/adj_Hm`, `Hp/adj_Hp` including uniform `crush` fractures), and non-terminal (`L1–L4`) adjacent posterior comparisons (`Ha/adj_Hp`, `Hm/adj_Hp`).
  - Paired with **`ml/segment.py :: predict_adaptive`**: runs fast single-pass YOLO when `≥ 5` vertebrae are found, and automatically runs multi-scale border zero-padding (`0.35, 0.70, 1.00 @ conf=0.18`) plus CLAHE contrast enhancement (`0.0, 0.40 @ conf=0.12`) when `< 5` vertebrae are segmented, recovering `11/12` (`100.0%` measurable) clinical compression fractures while holding control specificity at **95.2% (`99/104`)** (**94.83%** overall accuracy).
- **References:**
  1. Genant, H. K., Wu, C. Y., van Kuijk, C., & Nevitt, M. C. (1993). *Vertebral fracture assessment using a semiquantitative technique.* **Journal of Bone and Mineral Research**, 8(9), 1137–1148.
  2. Eastell, R., Cedel, S. L., Wahner, H. W., Riggs, B. L., & Melton, L. J. III (1991). *Classification of vertebral fractures.* **Journal of Bone and Mineral Research**, 6(3), 207–215.
- **Calibrated Genant SQ Bands:**
  - `≥ 0.80` (`< 20%` height loss): Normal (Genant Grade 0)
  - `0.75–0.80` (`20%–25%` loss): Mild (Genant Grade 1)
  - `0.60–0.75` (`25%–40%` loss): Moderate Fracture (Genant Grade 2)
  - `< 0.60` (`> 40%` loss): Severe Fracture (Genant Grade 3)

---

## 2. Documented Patient Radiograph References (`ml/validation/cases/`)

| Local Reference File | Patient & Clinical Ground Truth | Source & Citation | License |
| --- | --- | --- | --- |
| `normal_34m_lateral.jpg` | **34-year-old male**, normal lateral lumbar X-ray (normal lordosis, no slip, no fracture; right-facing) | Wikimedia Commons [`File:Lateral_lumbar_x_ray.jpg`](https://commons.wikimedia.org/wiki/File:Lateral_lumbar_x_ray.jpg) | CC BY-SA 4.0 |
| `normal_okpala_pmc4199170.png` | **Normal adult** lateral lumbosacral radiograph (Fig. 1a; left-facing) | Okpala, F. O. (2014). *Measurement of Lumbosacral Angle in Normal Radiographs: A Retrospective Study in Southeast Nigeria.* **Ann Med Health Sci Res**, 4(5):757–762 (`PMC4199170`) | Open Access (CC BY-NC-SA) |
| `normal_limbus_53f.jpg` | **53-year-old female**, normal curve & vertebral heights (incidental small anterior limbus ossicles at L4/L5; left-facing) | Wikimedia Commons [`File:Limbus_vertebrae_LWK_4_und_5_53W_-_CR_seitlich_-_001.jpg`](https://commons.wikimedia.org/wiki/File:Limbus_vertebrae_LWK_4_und_5_53W_-_CR_seitlich_-_001.jpg) (Hellerhoff) | CC BY-SA |
| `lordosis_normal_50deg_pmc4325488.png` | **Adult preoperative standing radiograph**, documented normal **L1–S1 Cobb = 50°** (`L4–S1 = 24°`) (Fig. 3a; left-facing) | **Int J Spine Surg** (`PMC4325488`, Fig. 3a) | Open Access |
| `hyperlordosis_wikimedia.jpg` | **Adult patient**, documented **Lumbar Hyperlordosis** (right-facing) | Wikimedia Commons [`File:Hyperlordosis_XRay_lat.jpg`](https://commons.wikimedia.org/wiki/File:Hyperlordosis_XRay_lat.jpg) | CC BY-SA 3.0 |
| `hypolordosis_kyphosis_63f_pmc6894966.png` | **63-year-old female**, lumbar degenerative kyphosis, preoperative standing **LL = −30°** (Fig. 6A; left-facing) | **Asian Spine J** (`PMC6894966`, Fig. 6A) | Open Access (CC BY-NC) |
| `spondylolisthesis_l4l5_g1_67m.png` | **67-year-old male**, **Grade I L4–L5 anterolisthesis** with lumbar spinal stenosis & Baastrup's disease (right-facing) | Wikimedia Commons [`File:LumbarSpinalStenosis_case1_X-ray.png`](https://commons.wikimedia.org/wiki/File:LumbarSpinalStenosis_case1_X-ray.png) | Open Access / CC |
| `spondylolisthesis_l5s1_57m.jpg` | **57-year-old male**, **L5–S1 spondylolisthesis vera** (`L1–L5` normal above slip; left-facing) | Wikimedia Commons [`File:Spondylolisthesis_vera_57M_-_CR_seitlich_-_001.jpg`](https://commons.wikimedia.org/wiki/File:Spondylolisthesis_vera_57M_-_CR_seitlich_-_001.jpg) (Hellerhoff) | CC BY-SA |
| `compression_fracture_l3_wikimedia.jpg` | **Adult patient**, **L3 wedge compression fracture** (left-facing) | Wikimedia Commons [`File:Compressionfracture.jpg`](https://commons.wikimedia.org/wiki/File:Compressionfracture.jpg) | Public Domain / CC |
| `compression_fracture_l4_wikimedia.jpg` | **Adult patient post fall from height**, **L4 wedge compression fracture** + focal kyphosis (left-facing) | Wikimedia Commons [`File:L4_compressionFracture2008.jpg`](https://commons.wikimedia.org/wiki/File:L4_compressionFracture2008.jpg) | CC BY-SA 3.0 |

---

## 3. Observed Pipeline Results (Original 10-Case Reference Suite)

| Reference Case | Facing | Lordosis (`L1–L5`) | Spondylolisthesis (`L1–S1`) | Compression Fracture (min ratio) |
| --- | --- | --- | --- | --- |
| `normal_34m_lateral.jpg` | right | `35.48°` (**normal**) | `L3-L4 -7.4% Normal` (**normal**) | `L5 0.88` (**normal**) |
| `normal_okpala_pmc4199170.png` | left | `13.99°` (*moderate borderline hypolordosis*) | `L2-L3 -3.9% Normal` (**normal**) | `L1 0.88` (**normal**) |
| `normal_limbus_53f.jpg` | left | `41.04°` (**normal**) | `L1-L2 -9.0% Normal` (**normal**) | `L1 0.89` (**normal**) |
| `lordosis_normal_50deg_pmc4325488.png` | left | `40.37°` (**normal**) | `L2-L3 -12.7% Normal` (**normal**) | `L2 0.91` (**normal**) |
| `hyperlordosis_wikimedia.jpg` | right | `57.49°` (**mild hyperlordosis**) | `L1-L2 -7.4% Normal` (**normal**) | `L5 0.93` (**normal**) |
| `hypolordosis_kyphosis_63f_pmc6894966.png` | left | `-19.50°` (**severe loss/kyphosis**) | `L2-L3 +7.7% Normal` (**normal**) | `L4 0.86` (**normal**) |
| `spondylolisthesis_l4l5_g1_67m.png` | right | `43.15°` (**normal**) | `L4-L5 +22.2% G1` (**mild anterolisthesis**) | `L5 0.91` (**normal**) |
| `spondylolisthesis_l5s1_57m.jpg` | left | `41.48°` (**normal**) | `L5-S1 +3.5% G1` (**mild anterolisthesis**, `SoftArgmaxCornerNet`) | `L2 0.86` (**normal**) |
| `compression_fracture_l3_wikimedia.jpg` | left | `46.64°` (**normal**) | `L1-L2 -13.2% Normal` (**normal**) | `L3 0.80` (`0.798` **mild fracture**) |
| `compression_fracture_l4_wikimedia.jpg` | left | `8.12°` (**moderate hypolordosis**) | `L4-L5 -26.3% Normal` (*fracture step suppressed by ML*) | `L4 0.60` (**severe fracture**) |

---

## 4. Expanded Open-Access Cohort Validation (`N = 355`, `validation_data_points.txt`)

- **Evaluation Discipline:** 5-Fold Stratified Out-of-Fold (OOF) Cross-Validation over `manifest_clean.json` (`zero stem overlap`, `zero train-on-test leakage`), running live adaptive `ml/segment.py` masks across all `355` radiographs; `SoftArgmaxCornerNet` (`ml/models/s1_softargmax.pt`) was trained exclusively on disjoint `BUU-LSPINE` stems.
- **Orientation (`detect_facing`):** **147/147 (100.0%)** across all human-verified lateral radiographs (`137` Wikimedia Commons `Category:X-rays_of_lumbar_hypolordosis` + `10` reference cases), up from `72.1%` baseline Sobel.
- **Lumbar Lordosis (`N = 243`: `139` positives [`138` Hypolordosis + `1` Hyperlordosis] + `104` healthy controls [`100` standing `BUU-LSPINE` Mendeley `10.17632/5jdfdgp762.1` + `4` reference]):** Sensitivity **91.4% (`127/139`)**, Specificity **75.0% (`78/104`)**, **Overall Accuracy 84.36% (`205/243`)** (Balanced Accuracy **83.2%**, up `+30.5 pp` from `53.9%` baseline); BUU Cobb correlation `r = 0.618`, `MAE = 6.09°`, `Bias = -1.90°` (`n = 99`).
- **Lumbar Spondylolisthesis (`N = 204`: `100` clinical [`38` Fraiwan Mendeley `10.17632/xkt857dsxk.1` + `56` Reyes Mendeley `10.17632/5jdfdgp762.1` + `4` Wikimedia + `2` reference] + `104` non-listhesis controls):** **98/100** multi-body measurable (`19/19` prior tight crops recovered by `segment.py`); Sensitivity **78.0% all (`78/100`) / 79.6% measurable (`78/98`)** (**89.5%** all-Fraiwan `34/38`, **91.7%** Fraiwan L3–L5 `22/24`, **70.4%** Reyes measurable `38/54`); Specificity **87.5% (`91/104`)**; **Overall Accuracy 82.84% all-100 (`169/204`) / 83.66% measurable (`169/202`)**, Balanced Measurable Accuracy **83.5%**.
- **Vertebral Compression Fracture (`N = 116`: `12` open-access single-panel clinical positives + `104` unfractured controls):** **11/12** measurable (recovered via live `segment.py :: predict_adaptive`); Sensitivity **91.7% all (`11/12`) / 100.0% measurable (`11/11`)**; Specificity **95.2% (`99/104`)**; **Overall Accuracy 94.83% (`110/116`)**, Balanced Measurable Accuracy **97.6%**. Open-access gap below 100 positives: major fracture X-ray repositories (`VinDr-SpineXR`, `Callisto DataHub`, `YUHS-VERTE-X`) require credentialed/DUA login.
- Complete per-image provenance and metric records are saved in [`validation_data_points.txt`](validation_data_points.txt).
