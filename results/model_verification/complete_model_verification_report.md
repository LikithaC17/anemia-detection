# Complete Model Audit, Debugging, and Pipeline Verification Report

**Project:** AI-Based Anemia Detection Using Image Processing, Machine Learning, Deep Learning, and Explainable AI  
**Audit Scope:** All 17 Trained Models (`15` Classical ML + `2` Deep Learning) across `3` Anatomical Modalities (`Eye Conjunctiva`, `Palmar Pallor`, `Nail Beds`) + Flask Web Application (`app.py`, `src/inference_service.py`, `templates/prediction.html`, `static/js/main.js`)  

---

## 1. Executive Summary

A full forensic inspection and direct-vs-Flask parity audit was performed across every trained model, checkpoint, preprocessing transform, feature extractor, scaler, class encoding, explainability module, and frontend/backend route in the project without altering any saved model checkpoints, Phase 1–6 metrics, or datasets.

### Key Findings

1. **Inference Pipeline Parity — 100% Verified (`0 / 136` Mismatches Across All 17 Models):**
   - **Direct Training-Compatible Inference (Test A)** vs. **Flask `/predict` & `src/inference_service.py` (Test B)** produced **100% identical binary predictions and probabilities (within `1e-4`)** across `136` tested `(modality, model_id, image)` combinations (`8` verified `Anemia`/`Non_Anemia` samples per model across `test.csv`, `validation.csv`, and `train.csv` × `17` models), as well as all `384 / 384` Eye test images for both `Custom CNN` (`TP=46, FN=14, TN=167, FP=157`) and `ResNet-18` (`TP=24, FN=36, TN=272, FP=52`).
   - Extracted `151` Classical ML features match saved Phase 3 feature CSVs (`eye_test_features.csv`, `palm_test_features.csv`, `nail_beds_test_features.csv`) in exact `feature_names.json` order within `float32` precision (`rtol=1e-5, atol=1e-5`).
   - All `15` Classical ML `.joblib` artifacts have `classes_ == [0, 1]` (`0 = Non_Anemia / NON-ANEMIC`, `1 = Anemia / ANEMIC`) and `n_features_in_ == 151`. Both Deep Learning checkpoints in `models/deep_learning/` have byte-identical SHA-256 hashes with their Phase 4 checkpoints (`best_custom_cnn_eye.pth`: `3cfa0f2665143be1`, epoch `6`; `best_resnet18_eye.pth`: `044938bf86b836ec`, epoch `5`).

2. **Confirmed Code Bug Fixed (`FIXED AND VERIFIED`):**
   - **Eye Conjunctiva Logistic Regression SHAP Failure (`KeyError: 'classifier'`):** `src/inference_service.py::explain_classical_ml()` previously indexed `model.named_steps["classifier"]`, whereas saved scikit-learn `Pipeline` objects use step names `['scaler', 'lr']` (`knn` uses `['scaler', 'knn']`, `svm` uses `['scaler', 'svm']`). Fixed by resolving the terminal estimator dynamically (`list(model.named_steps.values())[-1]`) and `model.named_steps.get("scaler")`. Verified live via `test_eye_logistic_regression_shap_fixed`.
   - **Pipeline Hardening Applied:** Added `PIL.ImageOps.exif_transpose()` before RGB conversion (`0 / 1,117` dataset test images have EXIF orientation != 1, leaving dataset inference unchanged while protecting real camera uploads), explicit `feature_names.json` ordering alignment in `extract_image_features()`, and explicit `classes_.index(0)` / `classes_.index(1)` lookup in `predict_classical_ml()`.

3. **Why Verified Preprocessed `Anemia` Images Sometimes Predict `NON-ANEMIC`:**
   - **Root Cause:** This behavior is **not** a Flask label-reversal or preprocessing bug; it reflects **genuine sensitivity limitations of specific trained Phase 3/4 models under severe class imbalance** (documented in `final_test_metrics.csv` and `model_error_analysis.csv`):
     - **Palmar Pallor (`66` Anemia vs `427` Non_Anemia, ~6.5:1):** `Random Forest` achieves only **4.55% Sensitivity** (`TP=3, FN=63` — predicting `NON-ANEMIC` on **95.45%** of anemic test palms) and `KNN (k=15)` achieves only **6.06% Sensitivity** (`TP=4, FN=62` — KNN lacks `class_weight="balanced"`). Even `SVM (RBF)` (default UI model) misses `22/66` (`33.3%` FN), while `Logistic Regression` achieves the highest Palm recall (`47/66`, `71.21%`). Additionally, scikit-learn `SVC(probability=True)` fits Platt probability calibration on unbalanced decision scores, so `P(Anemia)` can be `< 0.50` even when `SVM.predict()` outputs `ANEMIC`.
     - **Eye Conjunctiva (`60` Anemia vs `324` Non_Anemia, 5.4:1):** `ResNet-18` (default UI model) misses `36/60` anemic eye images (**40.00% Sensitivity**), `Random Forest` misses `56/60` (**6.67% Sensitivity**), and `KNN` misses `57/60` (**5.00% Sensitivity**), whereas `Custom CNN` achieves **76.67% Sensitivity (`46/60`)** and `Logistic Regression` achieves **71.67% (`43/60`)**.
     - **Nail Beds (`8` Anemia vs `232` Non_Anemia, 29:1):** Extreme class scarcity causes complete majority-class collapse (`0.00%` Sensitivity, `0/8` TP) in `SVM`, `Random Forest`, and `KNN`; `Decision Tree` catches `2/8` (`25.0%`) and `Logistic Regression` catches `3/8` (`37.5%`).

4. **Device Camera Scanning Workflow Added:**
   - Updated `/prediction` (`templates/prediction.html`, `static/js/main.js`, `static/css/style.css`) with a **Scan Image (Camera)** workflow supporting live `getUserMedia` video preview, **Capture Photo** via `<canvas>` to JPEG `File`, **Preview**, **Retake**, and submission through the exact same `/predict` validation and inference endpoint.

---

## 2. Deliverable Inventory (`results/model_verification/`)

| Artifact | Description |
|---|---|
| `model_inventory.csv` | Complete inventory of all 17 trained models, artifact paths, architectures/estimators, XAI support, and audit status |
| `modality_model_compatibility.csv` | Full 3×7 (`21`-pair) modality-model compatibility matrix verifying UI scoping & HTTP 400 backend guards (`17 VERIFIED`, `4 UNSUPPORTED`) |
| `class_mapping_verification.csv` | Label encoding parity across `dataset.py`, `.joblib` `classes_`, `evaluate_phase5_master.py`, and Flask `display_class` (`0=NON-ANEMIC`, `1=ANEMIC`) |
| `preprocessing_comparison.csv` | Training-time vs Flask preprocessing, color/texture `151`-feature extraction, `StandardScaler` wrapping, and ImageNet normalization parity |
| `checkpoint_verification.csv` | Exact byte sizes, SHA-256 prefixes, Phase 4 mirror parity, epoch/best CV metrics, and strict load verification across all 17 artifacts |
| `model_inference_comparison.csv` | Per-model summary of direct vs Flask parity (`8/8` parity & `8/8` XAI pass on all `17` models) |
| `prediction_test_results.csv` | Sample-by-sample predictions (`136` rows) across `test`, `validation`, and `train` splits comparing Direct vs Flask output and probabilities |
| `model_error_analysis.csv` | Full Phase 5 test-set confusion matrix counts (`TP/FN/TN/FP`), sensitivity/specificity/ROC-AUC, mean FN probability, and verified root causes |
| `automated_test_report.txt` | Complete verbose `pytest` log (`76 passed in 44.32s`, `0` failed, `0` skipped) |
| `complete_model_verification_report.md` | This comprehensive forensic verification report |

---

## 3. Recommended Follow-Up Strategies (Future Retraining / Calibration — Not Applied to Saved Checkpoints)

To preserve integrity of existing Phases 1–7 results and saved checkpoints, **no models were retrained and no decision thresholds were altered**. If sensitivity improvements on minority `Anemia` cases are desired in a future modeling iteration:
1. **Default Model Recommendation in UI:** Consider defaulting `Eye Conjunctiva` to `Custom CNN` (`76.67%` sensitivity vs `40.00%` for ResNet-18) or `Logistic Regression` (`71.67%`), and `Palmar Pallor` to `Logistic Regression` (`71.21%` sensitivity vs `66.67%` SVM / `4.55%` RF).
2. **Validation-Driven Threshold Tuning & Calibration:** Optimize probability thresholds on `validation.csv` (e.g., maximizing Youden's $J$ or $F_2$-score) rather than default `0.50`, and apply `CalibratedClassifierCV` where needed.
3. **Class-Imbalance Mitigation for Tree & Instance Models:** Apply SMOTE / class-balanced leaf sampling (`min_samples_leaf`, `class_weight="balanced_subsample"`) for Random Forest, distance/class-prior weighting for KNN, and collect additional positive `Nail Beds` Anemia samples (`8` test positives is currently too small for stable generalization).
