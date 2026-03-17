# 🐟 Hepatotoxicity Prediction of Marine Natural Products with Zebrafish Validation

> Graduation Thesis — A full computational pipeline for **predicting hepatotoxicity of marine natural compounds** using machine learning, with *in vitro* validation via zebrafish liver imaging.

---

## 📖 Overview

This project bridges **dry-lab machine learning** with **wet-lab zebrafish imaging** to study hepatotoxicity of natural compounds from the Chinese Marine Natural Products Database (CMNPD).

**Dry Lab:**
- Multi-branch fusion model (MolTriNet: BiLSTM + CNN-CAM + Transformer)
- Simple MLP baseline on MACCS + physicochemical features (176-dim)
- Full SHAP interpretability analysis
- ~25-experiment ablation study (features, architecture, TVI training strategy)
- Statistical investigation of why simple models outperform fusion models

**Wet Lab (In Silico Validation):**
- Computer-vision-based zebrafish liver injury scoring
- YOLOv8 liver region detection from microscopy images
- Statistical validation of model predictions against morphology endpoints

---

## 🗂️ Repository Structure

```
.
├── codes/                                          # All Python scripts
│   ├── model_prediction.py                         # Hepatotoxicity inference for new compounds
│   ├── cmnpd_dataset_analysis_and_model_comparison.py  # MolTriNet training & full benchmark
│   ├── ablation_experiments_for_mol_prediction.py  # ~25-experiment ablation study
│   ├── shap_interpretability_analysis.py           # SHAP explainability (9 analysis modules)
│   ├── why_simple_models_win.py                    # Dataset analysis & model complexity study
│   ├── analysis_zebrafish.py                       # CV-based zebrafish liver scoring
│   ├── analysis_hepatotoxicity.py                  # Zebrafish morphology statistics & LC50
│   ├── YOLO_annotation.py                          # GUI tool for YOLO bounding box labeling
│   └── YOLO_Train.py                               # YOLOv8s fine-tuning on zebrafish images
│
├── models/
│   └── All_MLP_model.pth                           # Final trained MLP (176-dim input)
│
└── ablation/
    └── *.pth                                       # Checkpoints for each ablation configuration
```

---

## ⚙️ Installation

Python ≥ 3.9 is recommended.

```bash
pip install torch torchvision numpy pandas scikit-learn rdkit-pypi \
            shap matplotlib seaborn scipy statsmodels scikit-posthocs \
            ultralytics openpyxl opencv-python
```

---

## 🔬 Module Details

### 1. Hepatotoxicity Prediction — `model_prediction.py`

Predicts hepatotoxicity for new compounds from SMILES strings using the trained MLP.

**Feature pipeline (176-dim):**
- MACCS fingerprints: 167-bit structural keys via RDKit
- Physicochemical properties (9): MW, ALogP, Rotatable Bonds, HBA, HBD, TPSA, Aromatic Rings, Heavy Atoms, QED — scaled with `RobustScaler`

**Model:** `SimpleMLPModel` — Linear → BatchNorm → ReLU → Dropout (×3 layers: 256→128→64→2)

**Input format** (`input.json`):
```json
[
  {"name": "Compound A", "SMILES": "CC(=O)Oc1ccccc1C(=O)O"},
  {"name": "Compound B", "SMILES": "c1ccc2ccccc2c1"}
]
```

**Usage:**
```bash
# Place All_MLP_model.pth and input.json in the same directory
python codes/model_prediction.py
```

**Output:**
```
=== Liver Toxicity Prediction Results ===

Compound A
   Predicted Liver Toxicity: true (High Liver Toxicity)
   Positive Probability: 0.8732
```

---

### 2. MolTriNet Training & Model Comparison — `cmnpd_dataset_analysis_and_model_comparison.py`

Trains the full **MolTriNet** multi-branch fusion architecture and benchmarks it against baseline models.

**MolTriNet architecture (3 parallel branches):**

| Branch | Input | Encoder | Output Dim |
|--------|-------|---------|-----------|
| Branch 1 | SMILES tokens (max 200) | Embedding → BiLSTM | 256 |
| Branch 2 | MACCS fingerprints (167-bit) | 1D-CNN with CAM attention (kernels: 7, 5) | 256 |
| Branch 3 | Physicochemical props (9-dim) | Linear → Transformer (1 head, dim=32) | 64 |

Branches are concatenated and passed through a fusion MLP (hidden=256) for binary classification.

**Training features:**
- TVI (Training-Validation Interchange): periodically swaps high-error samples between train/val sets to improve generalization
- Label smoothing (ε=0.1), gradient clipping, `ReduceLROnPlateau`
- Early stopping (patience=15), seed=42

**Metrics reported:** Accuracy, Precision, Recall, F1, MCC, AUROC, confusion matrix, ROC curve, PR curve

**Usage:**
```bash
python codes/cmnpd_dataset_analysis_and_model_comparison.py
```

---

### 3. Ablation Study — `ablation_experiments_for_mol_prediction.py`

Runs ~25 controlled experiments across four ablation dimensions.

#### Feature Ablation

| Config | Feature Input |
|--------|--------------|
| `Only-SMILES` | SMILES tokens only |
| `Only-MACCS` | MACCS fingerprints only (167-dim) |
| `Only-Physico` | Physicochemical properties only (9-dim) |
| `MACCS+Physico` | MACCS + Physico (176-dim) ← best single combo |
| `All-MLP` | All three features → simple MLP |
| `MolTriNet` | All three features → full fusion model |
| `MolTriNet-TVI` | MolTriNet + TVI training strategy |

#### Architecture Ablation

| Dimension | Values Tested |
|-----------|--------------|
| SMILES encoder | BiLSTM / GRU / RNN |
| CNN kernel sizes | (7,5) / (5,3) / (3,1) |
| Transformer heads | 1 / 2 / 4 / 8 |

#### TVI Hyperparameter Ablation

| Parameter | Values Tested |
|-----------|--------------|
| Start epoch | 5 / 10 / 20 / 30 |
| Iterations per cycle | 1 / 2 / 3 / 5 |
| Exchange ratio | 0.25 / 0.50 / 0.75 |

**Outputs saved:**
```
ablation/
├── *.pth                          # Model weights per experiment
├── *_history.pkl                  # Training loss/metric curves
├── *_metrics.pkl                  # Final test metrics
└── data/results/complete_results.csv

ablation_experiments_for_mol_prediction/figures/
├── main/          → overall comparison bar charts, all ROC curves
├── ablation_features/   → feature combination heatmap
├── ablation_architecture/  → architecture sensitivity charts
└── ablation_tvi/         → TVI parameter sweep charts
```

**Usage:**
```bash
python codes/ablation_experiments_for_mol_prediction.py
```

---

### 4. SHAP Interpretability Analysis — `shap_interpretability_analysis.py`

Trains the MLP (176-dim: MACCS + Physico) and runs comprehensive SHAP analysis across 9 modules.

**Analysis modules:**

| Part | Analysis |
|------|----------|
| Part 1 — Global | Feature importance ranking, summary beeswarm plot |
| Part 2 — Interaction | SHAP interaction values, top feature pairs heatmap |
| Part 3 — Local | Waterfall & force plots for individual molecules |
| Part 4 — Error Analysis | SHAP profiles of FP vs. FN misclassifications |
| Part 5 — MACCS Fingerprints | Bit-level importance, chemical substructure mapping |
| Part 6 — Physicochemical | Feature dependence & partial dependence plots |
| Part 7 — Clustering | K-means + hierarchical clustering in SHAP space |
| Part 8 — Comparative | Toxic vs. non-toxic SHAP distribution comparison |
| Part 9 — Publication | High-resolution, publication-ready figures |

**Additional analyses:**
- PCA and t-SNE dimensionality reduction on SHAP values
- Bootstrap confidence intervals (50 iterations) on feature importance
- Point-biserial correlation: physicochemical features vs. hepatotoxicity label

**Settings** (configurable in `Config`):

| Parameter | Default |
|-----------|---------|
| Background samples | 100 |
| Explained samples | 300 |
| Interaction samples | 100 |
| Bootstrap iterations | 50 |

**Usage:**
```bash
python codes/shap_interpretability_analysis.py
```

**Outputs:** `output_shap_mlp/figures/part1_global/` through `part9_publication/`

---

### 5. Why Simple Models Win — `why_simple_models_win.py`

A statistical investigation into why the simple MLP (All-MLP) outperforms the MolTriNet fusion model on this dataset.

**Analyses:**

1. **Dataset characterization** — class balance, SMILES length distribution, physicochemical feature statistics
2. **Feature-label correlations** — point-biserial correlation of each physicochemical property vs. hepatotoxicity label
3. **Model complexity vs. performance** — compares Logistic Regression, Random Forest, and sklearn MLP across feature subsets
4. **Learning curve analysis** — performance as a function of training set size
5. **Variance analysis** — model stability across multiple random seeds
6. **Statistical significance testing** — pairwise comparisons of model performance distributions

**Usage:**
```bash
python codes/why_simple_models_win.py
```

---

### 6. Zebrafish Image Analysis (CV) — `analysis_zebrafish.py`

Analyzes zebrafish liver microscopy images using classical computer vision to assign a 0–3 liver injury score.

**Pipeline per image:**
1. Resize to max 800px, convert to HSV
2. Detect orange/astaxanthin-stained background (H: 5–28°, S > 80, V > 120)
3. Otsu thresholding + morphological closing → foreground mask
4. Extract valid body contours (area > 300 px²), compute max solidity
5. Estimate liver ROI from anterior 20–50% of bounding box of top contours
6. Compute liver pallor (S < 45, V > 170) from ROI

**Scoring logic:**

| Score | Label | Primary Criterion |
|-------|-------|-------------------|
| 3 | Astaxanthin Overdose | Orange ratio > 0.40 |
| 2 | Liver Damage | pale_ratio > 0.025 OR max_solidity > 0.65 + fg_ratio > 0.28 |
| 1 | Mild Damage | pale_ratio 0.010–0.025 or moderate feature scores |
| 0 | Healthy | All features within normal range |

**Outputs:**
- `zebrafish_clean_analysis.png` — annotated image panels (original / foreground mask / pale map)
- `zebrafish_score_summary.png` — bar chart of injury scores per sample

**Configuration** (edit at top of script):
```python
UPLOAD_FOLDER = "InVitro_Assay_Analysis/microscope_observation"
OUTPUT_FOLDER = "InVitro_Assay_Analysis/"
REFERENCE_IMAGE = "InVitro_Assay_Analysis/Danio rerio.png"
```

**Usage:**
```bash
python codes/analysis_zebrafish.py
```

---

### 7. Hepatotoxicity Statistical Analysis — `analysis_hepatotoxicity.py`

Statistical analysis of zebrafish liver morphology scores from wet-lab exposure experiments (Ethanol vs. Astaxanthin vs. controls).

**Analysis pipeline:**

**Step 1 — LC50 estimation**
- Probit regression fit to dose–mortality data via `scipy.optimize.curve_fit`
- Bootstrap 95% CI (2000 iterations, `numpy.random.default_rng(42)`)
- Outputs `figures/dose_response_curves.pdf`

**Step 2 — Morphology score analysis**
- Kruskal–Wallis H-test across all groups
- Dunn post-hoc test with Bonferroni correction (`scikit-posthocs`)
- Fallback to t-test / Mann–Whitney per pair based on Shapiro–Wilk normality check
- Outputs `figures/morphology_score_boxplot.pdf`

**Step 3 — Model validation**
- Classifies each group as Positive (median score ≥ 2) or Negative
- Compares against model predictions (Ethanol → Toxic, Astaxanthin → Non-toxic)
- Prints validation accuracy

**Input file required** (place in working directory):

`morphology_data.csv` — expected columns:

| Column | Description |
|--------|-------------|
| `compound` | Compound name (e.g., `Ethanol`, `Astaxanthin`) |
| `concentration_value` | Numeric concentration |
| `concentration_label` | String label for the concentration |
| `survival_rate` | Survival rate (%) |
| `liver_morphology_score` | Integer score (0–3) |

**Usage:**
```bash
python codes/analysis_hepatotoxicity.py
```

**Outputs:**
```
figures/
├── dose_response_curves.pdf
└── morphology_score_boxplot.pdf
morphology_summary.xlsx
```

---

### 8. YOLO Annotation Tool — `YOLO_annotation.py`

Interactive GUI for drawing bounding boxes on zebrafish microscopy images to produce YOLO-format training labels.

**Controls:**

| Key / Action | Function |
|---|---|
| Left click + drag | Draw bounding box |
| `Space` | Confirm & advance to next image |
| `R` | Reset all boxes on current image |
| `Q` | Quit |

Labels are saved as `labels/train/<image_name>.txt` in normalized YOLO format:
```
0 <cx> <cy> <width> <height>
```

**Configuration:**
```python
IMAGE_FOLDER = "path/to/your/images"
SAVE_LABEL_FOLDER = "labels/train"
```

**Usage:**
```bash
python codes/YOLO_annotation.py
```

---

### 9. YOLO Training — `YOLO_Train.py`

Fine-tunes **YOLOv8s** on the annotated zebrafish liver dataset.

**Training configuration:**

| Parameter | Value |
|-----------|-------|
| Base model | `yolov8s.pt` |
| Epochs | 50 |
| Batch size | 4 |
| Image size | 640 × 640 |
| Early stopping patience | 7 |
| Validation set | Same as train (small dataset) |

**Usage:**
```bash
python codes/YOLO_Train.py
```

**Outputs:**
```
runs/detect/zebrafish_detector/
└── weights/
    ├── best.pt      ← use this in analysis_zebrafish.py
    └── last.pt
training_results.csv  ← epoch-level loss and mAP metrics
```

> After training, copy `best.pt` to `models/` and update `MODEL_PATH` in `analysis_zebrafish.py` (YOLO version).

---

## 📊 Data

| File | Description |
|------|-------------|
| `CMNPD_1.0_calc_prop.csv` | CMNPD v1.0 marine natural products with pre-computed molecular descriptors and `HEPATOTOXICITY_MODEL` labels (binary) |
| `input.json` | Example input for `model_prediction.py` |
| `morphology_data.csv` | Zebrafish wet-lab morphology scores *(not included, provide your own)* |
| Microscopy images | Zebrafish liver images for `analysis_zebrafish.py` *(not included)* |

**Required columns in `CMNPD_1.0_calc_prop.csv`:**
`SMILES`, `HEPATOTOXICITY_MODEL`, `MOLECULAR_WEIGHT`, `ALOGP`, `ROTATABLE_BONDS`, `HBA`, `HBD`, `POLAR_SURFACE_AREA`, `AROMATIC_RINGS`, `HEAVY_ATOMS`, `QED_WEIGHTED`

---

## 🔄 Recommended Workflow

```
1. Data prep
   └── CMNPD_1.0_calc_prop.csv  →  why_simple_models_win.py  (dataset EDA)

2. Model development
   └── cmnpd_dataset_analysis_and_model_comparison.py  (train MolTriNet & baselines)
   └── ablation_experiments_for_mol_prediction.py       (ablation study)
   └── shap_interpretability_analysis.py                (SHAP on best model)

3. Inference on new compounds
   └── input.json  →  model_prediction.py

4. Zebrafish imaging (wet lab)
   └── YOLO_annotation.py  →  YOLO_Train.py  →  analysis_zebrafish.py (YOLO version)
   └── analysis_zebrafish.py                  (CV version, no YOLO needed)

5. Statistical validation
   └── morphology_data.csv  →  analysis_hepatotoxicity.py
```

---

## 📄 License

This project is released for academic use only as part of a graduation thesis.

---

## 🙏 Acknowledgements

- [CMNPD](https://cmnpd.org/) — Chinese Marine Natural Products Database v1.0
- [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics) — object detection framework
- [SHAP](https://github.com/shap/shap) — SHapley Additive exPlanations
- [RDKit](https://www.rdkit.org/) — cheminformatics library
