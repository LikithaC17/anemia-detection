# Project-Wide Model Debugging & Verification Report (`results/full_model_debugging/`)

**Project:** AI-Based Anemia Detection Using Image Processing, Machine Learning, Deep Learning, and Explainable AI  
**Scope:** Phases 1–10 Forensic Investigation Across All 17 Trained Models & 3 Anatomical Modalities  

---

## 1. Executive Summary & Answers to the 10 Diagnostic Questions

### 1. Why Palm Decision Tree confidence was constant
- **Exact Root Cause:** `decision_tree_palmar_pallor.joblib` (`max_depth=5`, `26` total leaves, `22` leaves reached across all `493` test images) maps continuous 151-D feature vectors into **finite piecewise-constant hyper-rectangular leaves**, where `predict_proba()` outputs the leaf's empirical `class_weight="balanced"` training class ratio.
- **Forensic Proof (`palm_decision_tree_confidence_analysis.csv`):** All `12 / 12` inspected test Palm images produced unique image SHA-256 hashes and unique 151-D feature hashes (`12 / 12` unique). No feature collisions, no hardcoding, no column index reversal (`classes_=[0, 1]`), and no session caching occurred. However:
  - Multiple completely different images routed to **Leaf #23** (`P068.jpg`, `P073.jpg`, `P079.jpg`, `P1119.jpg`, `P018.jpg`, `P042.jpg` — `57 / 493` test images total, `11.6%` of the test cohort) and therefore all legitimately received **`P(Anemia) = 0.8309` (`83.09%` confidence)**.
  - Two distinct images (`P039.jpg`, `P046.jpg`) routed to **Leaf #41** (`73.49%`).
  - Six pure `Non_Anemia` leaves (`#34`, `#49`, `#11`, `#16`, `#29`, `#7`) all output **`P(Anemia) = 0.0000`** (`100.0%` `NON-ANEMIC` confidence across `140 / 493` test images).
- **Calibration & UI Resolution:** Palm Decision Tree probability calibration is weak (**Test Brier = `0.2391`, Test ECE = `0.2654`**). Rather than artificially randomizing confidence, Flask and the UI now display **`Leaf #ID Ratio`** alongside an explicit note explaining discrete leaf-node probability assignments.

### 2. Why Palm SVM, Random Forest, and KNN were failing
- **SVM (`svm_palmar_pallor.joblib`) — Platt Calibration vs. Balanced Hyperplane Contradiction:**
  - `SVC(class_weight="balanced", probability=True)` computes hard predictions via `decision_function(X) >= 0` (balanced hyperplane: Test Sensitivity `66.67%`, Specificity `75.18%`, Bal Acc `70.92%`, ROC-AUC `0.7750`), **but** computes `predict_proba` via unweighted Platt sigmoid scaling trained on the unbalanced `13.1%` positive prior.
  - As a result, **`145 / 493` Palm test predictions (`96.7%` of all `ANEMIC` predictions!) had `predict() == 1` while `P(Anemia) < 0.50`** (e.g., displaying **`ANEMIC` with `20.81%` confidence** on `P1119.jpg`), making SVM look broken in the web UI.
  - **Fix Applied:** Flask now exposes `decision_score`, `probability_mismatch`, and **`Platt Probability Score`** + **`Margin`** with an explicit notice whenever `predict()` and unweighted Platt `P(Anemia)` diverge.
- **Random Forest (`random_forest_palmar_pallor.joblib`) & KNN (`knn_palmar_pallor.joblib`) — Severe Minority Under-Prediction / Overfitting:**
  - Both hit **`1.0000` Training Balanced Accuracy** (`100%` memorization of training set) and collapse on minority Anemia recall on validation & test sets:
    - **Random Forest:** **Test Sensitivity = `4.55%` (`3 TP, 63 FN`)**, Specificity = `98.36%`, Bal Acc = `0.5145`, despite strong **ROC-AUC = `0.7888`** (its tree vote probabilities mostly stay between `0.15` and `0.45`, missing the `0.50` cutoff).
    - **KNN (`k=15`):** `KNeighborsClassifier` has no `class_weight` parameter; in 151-D scaled space, the `6.5:1` Non-Anemia density dominates `15`-neighbor voting, yielding **Test Sensitivity = `6.06%` (`4 TP, 62 FN`)**, Bal Acc = `0.5233`, despite **ROC-AUC = `0.7649`**.
  - **Dataset Shift Contributor (Phase 7):** Palmar Pallor merges two sub-distributions: `Palm_preprocessed` (`224×224` white-padded squares, `mean R = 175.7, V = 41.1`) and `dataset_cleaned` (`512×512` unpadded, `mean R = 149.5, V = 34.9`). Global color histograms include white padding pixels in `Palm_preprocessed`.

### 3. Why Nail Decision Tree worked only with some images
- **Exact Root Cause:** `decision_tree_nail_beds.joblib` is constrained to **`max_depth = 3` (`8` total leaves)** trained on only **`56` Anemia vs `977` Non-Anemia images**, and reached only **`6` leaves** on the `240`-image test set (`only 8` positive Anemia samples, `3.33%` prevalence):
  - **Leaf #7** captures `74` test images (`2 TP, 72 FP` at `P=0.7629`).
  - **Leaf #3** captures `92` test images (`4 FN, 88 TN` at `P=0.0994`).
  - Because `8` axis-aligned boxes cannot separate `151` color/texture features under `17.4:1` train / `29:1` test imbalance, only `2 / 8` positive test images happened to land in `Leaf #7`, while validation sensitivity (`58.3%`) collapsed to **`25.0%` (`Bal Acc = 0.4591`, `ROC-AUC = 0.4604`)** on test.

### 4. Why the other Nail models were failing
- Severe positive-class scarcity (`56` train / `12` val / `8` test Anemia samples) + high intra-class nail appearance variance caused **complete overfitting (`Train Bal Acc = 0.9974–1.0000`) and minority collapse on test**:
  - **Nail SVM:** `0.00%` Test Sensitivity (`0/8 TP`), `ROC-AUC = 0.2452`, `2` Platt mismatches (`FAILED`).
  - **Nail Random Forest:** `0.00%` Test Sensitivity (`0/8 TP`), `ROC-AUC = 0.4399` (`FAILED`).
  - **Nail KNN:** `0.00%` Test Sensitivity (`0/8 TP`), `ROC-AUC = 0.3200` (`FAILED`).
  - **Nail Logistic Regression:** Best on Val (`0.7254` Bal Acc), drops to **`37.5%` Test Sensitivity (`3/8 TP`), Bal Acc = `0.5625`, ROC-AUC = `0.4828`** (`PARTIALLY WORKING`, worse than random `0.50` AUC).

### 5. Why Eye Logistic Regression worked while the other models were inconsistent
- **Logistic Regression (`logistic_regression_eye_conjunctiva.joblib`)** uses L2 regularization (`C=0.01`) + `StandardScaler` + `class_weight="balanced"`, preventing memorization (`Train Bal Acc = 0.7305`, `Val = 0.7101`, `Test = 0.6762`, **Sensitivity = `71.67%` (`43/60 TP`), ROC-AUC = `0.7380`**, `0` Platt disagreements). Previously **Eye SHAP failed** (`KeyError: 'classifier'`) due to `Pipeline` step key `'lr'` vs `'classifier'` — **now `FIXED AND VERIFIED`**.
- **Why other Eye models felt inconsistent:**
  - **Eye SVM (`61.67%` Sens, `65.71%` Bal Acc):** `119 / 384` test samples have `predict() == 1` with Platt `prob_anemia < 0.50` (`FIXED AND VERIFIED` in Flask display).
  - **Eye Custom CNN (`76.67%` Sens, `51.54%` Spec, `64.10%` Bal Acc):** High Anemia recall (`46/60 TP`), deterministic in `.eval()` (`RepeatDiff = 0.0`), but high False Positives (`157/324`) and high ECE (`0.3327`).
  - **Eye ResNet-18 (`40.00%` Sens, `83.95%` Spec, `61.98%` Bal Acc):** Deterministic (`RepeatDiff = 0.0`), but misses **`36/60` (`60%`)** of true anemic Eye images because frozen `conv1–layer3` backbone yielded a conservative decision boundary (`PARTIALLY WORKING`). Previously ResNet-18 was UI default on Eye!
  - **Eye Decision Tree (`66.67%` Sens, `44.44%` Spec, `22` leaves):** Coarse discrete leaf probabilities (`ECE = 0.3257`, `180 FP`).
  - **Eye Random Forest (`6.67%` Sens, `56 FN`, `AUC = 0.7714`) & KNN (`5.00%` Sens, `57 FN`):** Severe majority-class bias at `0.50` probability cutoff (`FAILED` on recall).

### 6. Which issues were caused by Flask integration vs. 7. Model performance
- **Caused by Flask / UI Integration (Fixed):**
  1. `src/inference_service.py`: Eye `Logistic Regression` SHAP crashed with `KeyError: 'classifier'` (`Pipeline` used key `'lr'`).
  2. `src/inference_service.py` & `templates/prediction.html` / `dashboard.html`: Displayed raw `prob_anemia` (`<50%`) as the primary `Confidence Score` on balanced `SVM` `ANEMIC` predictions without flagging Platt mismatch or showing `decision_score`, and gave no leaf explanation for discrete `Decision Tree` probabilities.
  3. `config.py` & `static/js/main.js`: Defaulted `Eye` to `resnet18` (`40%` sens) and `Palm` to `svm` instead of `logistic_regression` (`71.7%` Eye / `71.2%` Palm sens), and didn't surface low-recall / experimental warnings on UI selection.
  4. `src/inference_service.py`: Added `ImageOps.exif_transpose()`, explicit `feature_names.json` alignment, and explicit `classes_` index lookup.
- **Caused by Underlying Model / Dataset Limitations (Preserved, Documented):**
  - Random Forest & KNN majority-class collapse at `0.50` threshold (`4.55%–6.67%` sens on Eye/Palm, `0%` on Nail).
  - Decision Tree finite leaf granularity (`26` leaves Palm, `22` Eye, `8` Nail) & uncalibrated weighted proportions.
  - `SVC(probability=True)` Platt calibration prior mismatch vs `class_weight="balanced"`.
  - ResNet-18 conservative Eye sensitivity (`40.0%`).
  - Nail Beds severe class scarcity (`8` positive test images; max test AUC `0.4828`).
  - `Palm_preprocessed` white-padding RGB covariate shift vs `dataset_cleaned`.

### 8. Fixed & Verified vs. 9. Needs Separate Training / Improvement
- **Verified Reliable (`VERIFIED` / `FIXED AND VERIFIED`):**
  - `Eye Logistic Regression` (`FIXED AND VERIFIED` — SHAP fixed, `71.7%` sens, `67.6%` bal acc)
  - `Eye Custom CNN` (`VERIFIED` — `76.7%` sens, `64.1%` bal acc, Grad-CAM/LayerCAM ok)
  - `Palm Logistic Regression` (`VERIFIED` — `71.2%` sens, `71.2%` bal acc, `0.769` AUC)
  - `Eye SVM` & `Palm SVM` (`FIXED AND VERIFIED` at inference/UI level; `61.7%`/`66.7%` sens, Platt mismatch explicitly flagged)
- **Needs Separate Validation-Based Tuning / Retraining (`FAILED` or `PARTIALLY WORKING`):**
  - **Threshold Calibration (No Retraining Needed First):** `Eye RF` (`AUC 0.771`), `Palm RF` (`AUC 0.789`), `Palm KNN` (`AUC 0.765`), `Eye ResNet-18` (`AUC 0.668`), plus **Isotonic/Sigmoid Recalibration** for `SVM`, `Logistic Regression`, `Custom CNN`, and `Decision Tree` on `validation.csv`.
  - **Separate Data Collection + Retraining Required:** All `5` `Nail Beds` models (`AUC 0.245–0.483`), `Palm` foreground masking/segmentation (removing white padding from `Palm_preprocessed` before color extraction), `ResNet-18` unfreezing `layer3` with focal loss / oversampling, and `KNN` SMOTE + class-weighted distance.

### 10. Final Application Modality Support Verdict
- **Eye Conjunctiva:** **GENUINELY SUPPORTED** (recommended defaults: `Logistic Regression` or `Custom CNN`; `Random Forest`/`KNN` flagged with low-recall warnings; DL Grad-CAM & ML SHAP operational).
- **Palmar Pallor:** **GENUINELY SUPPORTED** via Classical ML (`Logistic Regression` recommended default; `SVM`/`Decision Tree` supported with explicit Platt/leaf notices; `RF`/`KNN` flagged low-recall; Deep Learning **UNSUPPORTED** & blocked HTTP 400).
- **Nail Beds:** **EXPERIMENTAL / LIMITED GENERALIZATION** (pipeline parity `100%` verified, Deep Learning **UNSUPPORTED** & blocked HTTP 400; UI explicitly warns users that positive Nail training/test data is insufficient for reliable screening).

---

## 2. Generated Artifacts (`results/full_model_debugging/`)

- `complete_model_inventory.csv`
- `modality_model_compatibility.csv`
- `palm_decision_tree_confidence_analysis.csv`
- `palm_model_debugging.csv`
- `nail_model_debugging.csv`
- `eye_model_debugging.csv`
- `deep_learning_model_verification.csv`
- `preprocessing_consistency_report.csv`
- `class_mapping_report.csv`
- `direct_vs_flask_inference.csv` (`136 / 136` direct-vs-Flask parity verified)
- `model_error_analysis.csv`
- `automated_test_results.csv` (`79 / 79` pytest cases passed)
- `final_debugging_report.md` (this report)
