# AI-Based Anemia Detection Using Image Processing, Machine Learning, Deep Learning, and Explainable AI

[![Python](https://img.shields.io/badge/Python-3.14-blue.svg)](https://www.python.org/)
[![Framework](https://img.shields.io/badge/Flask-3.0+-green.svg)](https://palletsprojects.com/p/flask/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-orange.svg)](https://pytorch.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3+-yellow.svg)](https://scikit-learn.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-lightgrey.svg)](LICENSE)

> **Experimental Research & Medical Disclaimer**  
> This software is an experimental anemia-screening academic research prototype developed for image processing, classical machine learning, deep learning, and explainable AI benchmarking. It is **not** a certified medical device, and its predictions are **not** a substitute for professional medical diagnosis or complete blood count (CBC) hemoglobin laboratory testing.

---

## Overview & Problem Statement

Clinical anemia screening relies on invasive venous blood draws and laboratory hemoglobin assays that are not always immediately accessible in low-resource settings. Non-invasive pallor assessment inspects pale microvascular beds, but visual inspection alone is subjective and affected by ambient lighting and skin-tone variation.

This project investigates automated binary anemia classification (`ANEMIC` vs. `NON-ANEMIC`) across three peripheral anatomical modalities:
- **Eye Conjunctiva** (palpebral mucosa)
- **Palmar Pallor** (palm skin and palmar creases)
- **Nail Beds** (subungual nail-tip region)

It combines patient-stratified dataset auditing, handcrafted color/texture feature engineering, classical Machine Learning, Deep Learning transfer learning, post-hoc Explainable AI (XAI), forensic pipeline verification, and a responsive Flask web application with persistent **Prediction History**.

### Core Objectives
1. Audit, deduplicate, and split multi-modality clinical image collections without patient leakage across train, validation, and test partitions.
2. Benchmark five classical ML algorithms using `151` engineered color and texture features across all three modalities.
3. Evaluate custom and pretrained CNN architectures (`Custom CNN`, `ResNet-18`) on Eye Conjunctiva images.
4. Provide model interpretability (`Grad-CAM`, `LayerCAM`, `Guided Backpropagation`, `Guided Grad-CAM`, and `SHAP`).
5. Deploy a streamlined Flask web interface for single-image upload prediction, interactive dashboards, modality-scoped model comparisons, and persistent SQLite prediction history.

---

## System Architecture

```mermaid
flowchart TD
    A["Single Image Upload (JPG / JPEG / PNG)"] --> B["Format, Size & PIL Validation + EXIF Transpose"]
    B --> C{"Modality & Model Dispatcher"}

    C -->|"Eye / Palm / Nail Beds (Classical ML)"| D["151-Feature Extractor<br/>(115 Color + 36 Texture Features)"]
    D --> E["Embedded StandardScaler (SVM, LR, KNN)"]
    E --> F["Classifier Inference (LR, SVM, RF, KNN, DT)"]
    F --> G["SHAP Waterfall Engine (Eye Classical ML)"]

    C -->|"Eye Conjunctiva Only (Deep Learning)"| H["RGB Resize (224x224) + ImageNet Normalization"]
    H --> I["Custom CNN / ResNet-18"]
    I --> J["Grad-CAM / LayerCAM / Guided Backprop"]

    F --> K["Flask UI: Prediction, Dashboard, Comparison, XAI"]
    I --> K
    G --> K
    J --> K
    K --> L["SQLite Prediction History (Snapshots & Safe Delete)"]
```

---

## Supported Modalities & Datasets (Verified Counts)

All counts below come directly from [results/phase1/dataset_summary.csv](results/phase1/dataset_summary.csv) and [results/phase2/split_summary.json](results/phase2/split_summary.json):

- **Total Discovered Files:** `7,377` (`Palm_preprocessed`: `2,818` JPEG RGB `224x224` with `85` internal duplicates; `dataset_cleaned`: `4,559` JPEG RGB `512x512` with `0` duplicates)
- **Excluded During Cleaning:** `8` duplicate/conflict images -> **`7,369` usable images** across **`1,438` connected subject clusters**
- **Patient Leakage Prevention:** `0` subject overlap across Train / Validation / Test (`70:15:15` cluster-stratified)

| Modality | Total Usable | Train (`69.7%`) | Validation (`15.14%`) | Test (`15.16%`) | Test Prevalence (`Anemia`) | Supported Models |
|---|---|---|---|---|---|---|
| **Eye Conjunctiva** | `2,611` | `1,830` (`285` / `1,545`) | `397` (`62` / `335`) | `384` (`60` / `324`) | `15.62%` | `5` Classical ML + `2` Deep Learning (`7` total) |
| **Palmar Pallor** | `3,249` | `2,273` (`298` / `1,975`) | `483` (`60` / `423`) | `493` (`66` / `427`) | `13.39%` | `5` Classical ML only (`DL` unsupported) |
| **Nail Beds** *(Experimental)* | `1,509` | `1,033` (`56` / `977`) | `236` (`12` / `224`) | `240` (`8` / `232`) | `3.33%` | `5` Classical ML only (`DL` unsupported) |
| **All Modalities** | **`7,369`** | **`5,136`** | **`1,116`** | **`1,117`** | **`12.00%`** | **`17` Trained Models** |

### Dataset Attribution & Local Setup
1. **`dataset_cleaned.zip`** — Collected and preprocessed by [Shreenisha-S30](https://github.com/Shreenisha-S30)
2. **`Palm_preprocessed.zip`** — Collected by [Shreenisha-S30](https://github.com/Shreenisha-S30) and preprocessed by [thejuthejaskg-lab](https://github.com/thejuthejaskg-lab)

Raw images and archives are excluded from version control in `.gitignore`. To reproduce offline training/audits locally, place `dataset_cleaned.zip` and `Palm_preprocessed.zip` in `datasets/` and extract them there.

---

## Preprocessing, ML & DL Pipelines

### 1. Image Preprocessing & Handcrafted Features (Classical ML)
- Images are opened via `PIL.Image`, oriented safely with `ImageOps.exif_transpose()`, and converted to `uint8` RGB (`src/inference_service.py`).
- **151 Handcrafted Features** (`src/feature_extraction/`):
  - **Color (`115`):** RGB & HSV channel means and standard deviations (`12`), normalized RGB + clinical pallor indices (Erythema Index, R/G ratio) (`7`), 16-bin normalized RGB histograms (`48`), and 16-bin HSV histograms (`48`).
  - **Texture (`36`):** Grayscale (`<=256x256`) GLCM statistics at distances `[1, 3]` over 4 angles (`24`), 10-bin uniform LBP (`10`), and Sobel gradient magnitude mean/std (`2`).
- **Models & Scaling (`src/machine_learning/`):**
  - `Logistic Regression`, `Support Vector Machine (RBF)`, and `K-Nearest Neighbors (k=15)` use `sklearn.pipeline.Pipeline` with `StandardScaler`.
  - `Random Forest` and `Decision Tree` operate directly on aligned `151` features (`feature_names.json`).

### 2. Deep Learning Pipeline (Eye Conjunctiva Only)
- **Preprocessing (`src/deep_learning/transforms.py`):** `ImageOps.exif_transpose()` -> `RGB` -> bilinear resize to `224x224` -> `ToTensor()` -> ImageNet normalization (`mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`).
- **Models (`src/deep_learning/`):**
  - **Custom CNN (`AnemiaCNN`):** 4-stage `Conv-BatchNorm-ReLU-MaxPool` backbone + global average pooling + dropout regularized linear head (`models/deep_learning/cnn/best_custom_cnn_eye.pth`, epoch `6`).
  - **ResNet-18 Transfer Learning:** ImageNet-pretrained `resnet18` with `conv1–layer3` frozen and `layer4 + fc` fine-tuned (`best_resnet18_eye.pth`, epoch `5`, excluded from Git via `.gitignore` due to `>100 MB` GitHub limit).

---

## Model Evaluation Results (Hold-Out Test Set, $N = 1,117$)

Metrics below are verified directly from [results/phase5/reports/final_test_metrics.csv](results/phase5/reports/final_test_metrics.csv) (`0 = NON-ANEMIC`, `1 = ANEMIC`):

### Eye Conjunctiva ($N = 384$: `60` Anemia, `324` Non-Anemia)
| Model | Type | Accuracy | Balanced Acc | Precision | Recall / Sens | Specificity | F1-Score | ROC-AUC |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Logistic Regression** | Classical ML | `64.84%` | **`67.62%`** | `26.71%` | `71.67%` | `63.58%` | `0.3891` | `0.7380` |
| **SVM (RBF)** | Classical ML | `68.49%` | `65.71%` | `27.41%` | `61.67%` | `69.75%` | `0.3795` | `0.7334` |
| **Custom CNN** | Deep Learning | `55.47%` | `64.10%` | `22.66%` | **`76.67%`** | `51.54%` | `0.3498` | `0.6820` |
| **ResNet-18** | Deep Learning | `77.08%` | `61.98%` | `31.58%` | `40.00%` | `83.95%` | `0.3529` | `0.6677` |
| **Decision Tree** | Classical ML | `47.92%` | `55.56%` | `18.18%` | `66.67%` | `44.44%` | `0.2857` | `0.6202` |
| **Random Forest** | Classical ML | `85.42%` | `53.33%` | `100.00%` | `6.67%` | `100.00%` | `0.1250` | **`0.7714`** |
| **KNN ($k=15$)** | Classical ML | `84.38%` | `52.04%` | `50.00%` | `5.00%` | `99.07%` | `0.0909` | `0.6845` |

### Palmar Pallor ($N = 493$: `66` Anemia, `427` Non-Anemia)
| Model | Type | Accuracy | Balanced Acc | Precision | Recall / Sens | Specificity | F1-Score | ROC-AUC |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Logistic Regression** | Classical ML | `71.20%` | **`71.20%`** | `27.65%` | **`71.21%`** | `71.19%` | `0.3983` | `0.7694` |
| **SVM (RBF)** | Classical ML | `74.04%` | `70.92%` | `29.33%` | `66.67%` | `75.18%` | `0.4074` | `0.7750` |
| **Decision Tree** | Classical ML | `61.87%` | `57.49%` | `17.89%` | `51.52%` | `63.47%` | `0.2656` | `0.6101` |
| **KNN ($k=15$)** | Classical ML | `86.21%` | `52.33%` | `40.00%` | `6.06%` | `98.59%` | `0.1053` | `0.7649` |
| **Random Forest** | Classical ML | `85.80%` | `51.45%` | `30.00%` | `4.55%` | `98.36%` | `0.0789` | **`0.7888`** |

### Nail Beds ($N = 240$: `8` Anemia, `232` Non-Anemia)
| Model | Type | Accuracy | Balanced Acc | Precision | Recall / Sens | Specificity | F1-Score | ROC-AUC |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Logistic Regression** | Classical ML | `73.75%` | **`56.25%`** | `4.92%` | **`37.50%`** | `75.00%` | `0.0870` | **`0.4828`** |
| **Random Forest** | Classical ML | `96.67%` | `50.00%` | `0.00%` | `0.00%` | `100.00%` | `0.0000` | `0.4399` |
| **KNN ($k=15$)** | Classical ML | `96.67%` | `50.00%` | `0.00%` | `0.00%` | `100.00%` | `0.0000` | `0.3200` |
| **SVM (RBF)** | Classical ML | `95.83%` | `49.57%` | `0.00%` | `0.00%` | `99.14%` | `0.0000` | `0.2452` |
| **Decision Tree** | Classical ML | `65.42%` | `45.91%` | `2.53%` | `25.00%` | `66.81%` | `0.0460` | `0.4604` |

---

## Explainable AI (XAI)

- **Eye Conjunctiva — Deep Learning (`Custom CNN`, `ResNet-18`):** Real-time 4-panel saliency outputs (`Grad-CAM`, `LayerCAM`, `Guided Backpropagation`, and `Guided Grad-CAM`).
- **Eye Conjunctiva — Classical ML:** Real-time `SHAP` waterfall attributions and top positive/negative feature contributions (`LinearExplainer` for Logistic Regression, `TreeExplainer` for Random Forest / Decision Tree, and bounded `KernelExplainer` for SVM / KNN).
- **Palmar Pallor & Nail Beds:** SHAP background distributions are calibrated solely for Eye Conjunctiva pipelines; the UI and saved history snapshots clearly state when XAI is unavailable rather than generating synthetic plots.

---

## Flask Web Application Features

Six streamlined navigation routes in `templates/base.html`:
1. **Home (`/`):** Concise research overview, supported anatomical modalities, technology summary, and launch action.
2. **Prediction (`/prediction`, `/predict`):** Single-image file upload (`JPG`, `JPEG`, `PNG` up to `16 MB` via browse or drag-and-drop; live camera scanning removed), image preview with `Replace`/`Remove`, modality-filtered model selector with reliability/calibration advisories, and binary `ANEMIC` / `NON-ANEMIC` output with confidence/margin/leaf diagnostics.
3. **Dashboard (`/dashboard`):** Displays the latest prediction summary, zoomable input preview, pre-evaluated Phase 5 test metrics, confusion matrix, and ROC curve, plus **Customize Dashboard** (`SortableJS`), **Save Layout** (`localStorage`), and **Reset Layout** controls.
4. **Model Comparison (`/model_comparison`):** Interactive Canvas bar chart, metrics table, ROC curves, and Precision-Recall curves scoped strictly to the analyzed modality's compatible models.
5. **Explainable AI (`/explainable_ai`):** Displays generated saliency maps or SHAP waterfall/feature tables for Eye predictions and explicit availability notices for other modalities.
6. **Prediction History (`/prediction_history`, `/prediction_history/<prediction_id>`):**
   - Automatically saves every completed `/predict` analysis into SQLite (`instance/prediction_history.db`) with immutable snapshots of prediction outputs, Phase 5 model evaluation metrics, and Explainable AI artifacts.
   - Filterable by search keyword, modality, `ANEMIC`/`NON-ANEMIC`, and date.
   - Dedicated **View Details** view organized into three sections: **Prediction Details**, **Model Evaluation Snapshot**, and **Explainable AI**.
   - **Individual Delete** and **Delete All** actions protected by confirmation dialogs, `POST` validation, path traversal checks, and reference-safe cleanup of `static/generated/` without touching datasets, checkpoints, or Phase 1–6 reports.

---

## Technical Contributions – Likitha C (@LikithaC17)

The following implementation and development work was carried out by **Likitha C (@LikithaC17)** as the Lead Developer and System Architect of the project:

- **ML & DL Engineering:** Engineered `151` handcrafted color/texture features, trained `15` classical ML pipelines across 3 modalities, built Custom CNN and transfer-learned ResNet-18 pipelines, and managed model serialization/checkpointing.
- **Model Evaluation & Debugging:** Conducted patient-stratified Phase 2 splitting, Phase 5 holdout evaluation ($N=1,117$), confusion matrix/ROC/PR reporting, and full-project forensic debugging (`results/model_verification/`, `results/full_model_debugging/`).
- **Explainable AI:** Integrated `SHAP`, `Grad-CAM`, `LayerCAM`, `Guided Backpropagation`, and `Guided Grad-CAM`.
- **Flask Web Application & Testing:** Built the multi-page Flask application, customizable dashboard, persistent SQLite Prediction History with individual and bulk deletion, and automated `pytest` suites.

---

## Technology Stack

- **Backend & Storage:** Python 3.10+ (`3.14`), Flask (`>=3.0.0`), Werkzeug, SQLite (`sqlite3`)
- **Machine Learning & Image Processing:** `scikit-learn`, `scikit-image`, `opencv-python`, `Pillow`, `NumPy`, `SciPy`, `Pandas`, `Joblib`
- **Deep Learning & XAI:** `PyTorch`, `torchvision`, `SHAP`, `Matplotlib`, `Seaborn`
- **Frontend & Testing:** HTML5, CSS3, Vanilla JavaScript, HTML5 Canvas Charts, `SortableJS`, `pytest`

---

## Project Folder Structure

```text
Anemia Detection/
├── app.py                              # Flask application routes, upload handling & history integration
├── config.py                           # App configuration, supported modalities & paths
├── requirements.txt                    # Python dependencies
├── datasets/                           # Dataset directory (.gitkeep; local zips/images excluded)
├── instance/                           # Runtime SQLite prediction history DB (excluded from Git)
├── models/
│   ├── classical_ml/                   # 15 trained scikit-learn .joblib models (Eye, Palm, Nail Beds)
│   └── deep_learning/                  # Custom CNN & ResNet-18 checkpoints
├── results/
│   ├── phase1/ ... phase6/             # Audits, splits, 151 features, metrics, charts, XAI reports
│   ├── model_verification/             # 17-model forensic parity audit reports
│   └── full_model_debugging/           # Complete 13-file debugging & calibration diagnostics
├── scripts/                            # Dataset, audit & verification scripts
├── src/
│   ├── dashboard_data.py               # Read-only Phase 1-6 metrics loader
│   ├── history_service.py              # SQLite Prediction History & safe artifact cleanup
│   ├── inference_service.py            # Preprocessing parity, ML/DL inference & XAI generation
│   ├── deep_learning/                  # AnemiaCNN, ResNet-18, Dataset, Transforms & Training
│   ├── evaluation/                     # Phase 3 & Phase 5 evaluation pipelines
│   ├── explainability/                 # Grad-CAM, LayerCAM, Guided Backprop & SHAP engines
│   ├── feature_extraction/             # 151 color & texture feature extractors
│   └── machine_learning/               # SVM, RF, LR, KNN, DT training modules
├── static/                             # Stylesheets, client JS, charts, generated artifacts
├── templates/                          # Jinja2 HTML templates (6-item nav, history, detail view)
└── tests/                              # Automated pytest test suites (84 tests)
```

---

## Installation & Usage

### Setup
```powershell
git clone https://github.com/LikithaC17/anemia-detection.git
cd anemia-detection

python -m venv venv
.\venv\Scripts\Activate.ps1

pip install -r requirements.txt
```

### Run the Web Application
```powershell
python app.py
```
Open locally at `http://127.0.0.1:5001/`.

### Run Automated Tests
```powershell
python -m pytest tests/ -v
```

---

## Limitations & Future Scope

- **Class Imbalance & Calibration:** `Random Forest` and `KNN` under-predict minority `Anemia` at the default `0.50` cutoff (`4.55%–6.67%` sensitivity on Eye/Palm) despite competitive ROC-AUC (`0.7649–0.7888`). `SVC(probability=True)` Platt calibration diverges from its `class_weight="balanced"` hyperplane, and `Decision Tree` outputs discrete weighted leaf proportions (`max_depth` 3–5). Future validation-driven calibration (`Isotonic` / threshold tuning) can resolve threshold collapse without changing model architecture.
- **Nail Beds Scarcity:** Only `8` positive Anemia samples exist in the Nail Beds test set (`56` train / `12` val); additional positive clinical samples are required before reliable Nail Beds deployment.
- **Palm Subset Shift:** `Palm_preprocessed` contains `224x224` white-padded squares (`mean R = 175.7`), shifting global color histograms relative to `dataset_cleaned` (`512x512`, `mean R = 149.5`). Foreground hand masking is recommended before retraining.
- **ResNet-18 Checkpoint Size:** `best_resnet18_eye.pth` (`111.96 MB`) exceeds GitHub's `100 MB` file limit and is excluded via `.gitignore`.

---

## Contributors

| Contributor | GitHub Profile | Contributions |
|---|---|---|
| **Likitha C** | [@LikithaC17](https://github.com/LikithaC17) | **Lead Developer & System Architect**<br/>- End-to-end design and execution of Phases 3–7.<br/>- Handcrafted feature extraction (151 features) & classical ML pipelines.<br/>- Deep learning modeling (Custom CNN & ResNet-18).<br/>- Model evaluation and performance benchmarking ($N=1,117$).<br/>- Explainable AI implementation (SHAP, Grad-CAM, LayerCAM, Guided Backprop).<br/>- Flask web application development, Prediction History persistence, and automated testing suites. |
| **Shreenisha S** | [@Shreenisha-S30](https://github.com/Shreenisha-S30) | Dataset Collection and Preprocessing (`dataset_cleaned.zip`) |
| **Thejas K G** | [@thejuthejaskg-lab](https://github.com/thejuthejaskg-lab) | Dataset Preprocessing (`Palm_preprocessed.zip`) |
| **Srivatsa K** | [@SrivatsaKulkarni1](https://github.com/SrivatsaKulkarni1) | Evaluation and Testing |

---

## License

This project is open-source under the [MIT License](LICENSE).
