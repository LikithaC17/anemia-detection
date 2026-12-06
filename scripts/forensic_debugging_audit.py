"""
Forensic Investigation Script for Phases 2-7:
- Phase 2: Palm Decision Tree leaf-node / constant confidence forensic
- Phase 3-5: Train vs Validation vs Test metrics, Platt probability mismatch, calibration (Brier/ECE)
- Phase 6: Deep Learning repeatability, normalization, eval-mode verification
- Phase 7: Dataset distribution, image resolution, lighting/color shift between subsets
"""

import hashlib
import io
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from app import app
from config import Config
from src.deep_learning.custom_cnn import get_custom_cnn
from src.deep_learning.resnet18_model import get_resnet18_transfer_model
from src.deep_learning.transforms import get_val_transforms
from src.feature_extraction.color_features import extract_color_features
from src.feature_extraction.texture_features import extract_texture_features
from src.inference_service import extract_image_features, get_feature_names


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        mask = (y_prob >= bins[i]) & (y_prob < bins[i + 1] if i < n_bins - 1 else y_prob <= bins[i + 1])
        if np.any(mask):
            acc = np.mean(y_true[mask])
            conf = np.mean(y_prob[mask])
            ece += (np.sum(mask) / n) * abs(acc - conf)
    return float(ece)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def investigate_palm_dt():
    print("\n" + "=" * 80)
    print("PHASE 2: PALM DECISION TREE CONSTANT CONFIDENCE FORENSIC")
    print("=" * 80)

    dt = joblib.load(Config.CLASSICAL_ML_DIR / "decision_tree_palmar_pallor.joblib")
    f_names = get_feature_names()
    print(f"Estimator: {type(dt).__name__} | depth={dt.get_depth()} | n_leaves={dt.get_n_leaves()} | classes_={list(dt.classes_)}")

    palm_test_df = pd.read_csv(Config.PHASE3_RESULTS / "features" / "palm_test_features.csv")
    X_palm_test = palm_test_df[f_names].values
    y_palm_test = palm_test_df["target_binary"].values
    leaf_ids_all = dt.apply(X_palm_test)
    probs_all = dt.predict_proba(X_palm_test)[:, 1]
    preds_all = dt.predict(X_palm_test)

    unique_leaves, counts = np.unique(leaf_ids_all, return_counts=True)
    print(f"Unique leaves hit across {len(X_palm_test)} Palm test images: {len(unique_leaves)} / {dt.get_n_leaves()} total tree leaves")
    for lid, cnt in sorted(zip(unique_leaves, counts), key=lambda x: -x[1]):
        p_val = probs_all[leaf_ids_all == lid][0]
        raw_n = int(dt.tree_.n_node_samples[lid])
        w_vals = dt.tree_.value[lid][0]
        print(f"  Leaf {int(lid):>2}: test_hits={cnt:>3} | P(Anemia)={p_val:.4f} | pred={'ANEMIC' if p_val>=0.5 else 'NON-ANEMIC':<10} | train_samples={raw_n:>4} | weighted_val=[{w_vals[0]:.3f}, {w_vals[1]:.3f}]")

    # Select 12 distinct Palm images (mix Anemia/Non_Anemia, Palm_preprocessed/dataset_cleaned)
    manifest_test = pd.read_csv(Config.PHASE2_RESULTS / "test.csv")
    palm_m = manifest_test[manifest_test["modality"] == "Palm"]
    sel = pd.concat([
        palm_m[(palm_m["class_label"] == "Anemia") & (palm_m["dataset"] == "Palm_preprocessed")].head(4),
        palm_m[(palm_m["class_label"] == "Anemia") & (palm_m["dataset"] == "dataset_cleaned")].head(2),
        palm_m[(palm_m["class_label"] == "Non_Anemia") & (palm_m["dataset"] == "Palm_preprocessed")].head(4),
        palm_m[(palm_m["class_label"] == "Non_Anemia") & (palm_m["dataset"] == "dataset_cleaned")].head(2),
    ], ignore_index=True)

    app.config["TESTING"] = True
    feat_hashes = set()
    print("\n12-Image Individual Trace (Direct vs Flask):")
    with app.test_client() as client:
        for _, r in sel.iterrows():
            img_p = Path(r["image_path"])
            raw_bytes = img_p.read_bytes()
            img_sha = sha256_bytes(raw_bytes)[:12]
            feats, _ = extract_image_features(img_p)
            f_sha = sha256_bytes(feats.astype(np.float64).tobytes())[:12]
            feat_hashes.add(f_sha)

            X = feats.reshape(1, -1)
            leaf_id = int(dt.apply(X)[0])
            raw_pred = int(dt.predict(X)[0])
            proba = dt.predict_proba(X)[0]

            resp = client.post(
                "/predict",
                data={"modality": "palmar_pallor", "model_id": "decision_tree", "image": (io.BytesIO(raw_bytes), img_p.name)},
                headers={"X-Requested-With": "XMLHttpRequest"},
                content_type="multipart/form-data",
            ).get_json()["result"]

            print(
                f"  {img_p.name:<10} ({r['dataset']:<17}, {r['class_label']:<10}) "
                f"img={img_sha} feat={f_sha} leaf={leaf_id:>2} "
                f"direct_proba=[{proba[0]:.4f},{proba[1]:.4f}] -> "
                f"Flask={resp['display_class']:<10} conf={resp['confidence']}% P(An)={resp['prob_anemia']}"
            )
    print(f"Unique 151-D feature hashes among 12 images: {len(feat_hashes)}/12")


def audit_all_ml_splits_and_calibration():
    print("\n" + "=" * 80)
    print("PHASES 3-5 & 7: CLASSICAL ML TRAIN vs VAL vs TEST & CALIBRATION AUDIT")
    print("=" * 80)

    f_names = get_feature_names()
    mod_prefix = {
        "eye_conjunctiva": "eye",
        "palmar_pallor": "palm",
        "nail_beds": "nail_beds",
    }

    for mod_key, mod_info in Config.SUPPORTED_MODALITIES.items():
        pref = mod_prefix[mod_key]
        tr_df = pd.read_csv(Config.PHASE3_RESULTS / "features" / f"{pref}_train_features.csv")
        va_df = pd.read_csv(Config.PHASE3_RESULTS / "features" / f"{pref}_val_features.csv")
        te_df = pd.read_csv(Config.PHASE3_RESULTS / "features" / f"{pref}_test_features.csv")
        print(f"\n--- Modality: {mod_info['display_name']} ---")
        for model_id, meta in mod_info["models"].items():
            if meta["type"] != "Classical ML":
                continue
            m = joblib.load(Config.CLASSICAL_ML_DIR / f"{model_id}_{mod_key}.joblib")
            parts = []
            for sname, sdf in [("Train", tr_df), ("Val", va_df), ("Test", te_df)]:
                X = sdf[f_names].values
                y = sdf["target_binary"].values
                yp = m.predict(X)
                yprob = m.predict_proba(X)[:, list(m.classes_).index(1)]
                sens = recall_score(y, yp, pos_label=1, zero_division=0)
                spec = recall_score(y, yp, pos_label=0, zero_division=0)
                bal = balanced_accuracy_score(y, yp)
                auc = roc_auc_score(y, yprob)
                brier = brier_score_loss(y, yprob)
                ece = expected_calibration_error(y, yprob)
                # Check predict() vs predict_proba()>=0.5 disagreement
                disagree = int(np.sum((yp == 1) != (yprob >= 0.5)))
                pred1_prob_lt_05 = int(np.sum((yp == 1) & (yprob < 0.5)))
                parts.append(
                    f"{sname}:Bal={bal:.3f},Sens={sens:.3f},Spec={spec:.3f},AUC={auc:.3f},Brier={brier:.3f},ECE={ece:.3f},Disagree={disagree}(pred1&p<0.5:{pred1_prob_lt_05})"
                )
            print(f"  {model_id:<20} | " + " | ".join(parts))


def audit_dl_models():
    print("\n" + "=" * 80)
    print("PHASE 6: DEEP LEARNING MODEL REPEATABILITY, EVAL MODE & CALIBRATION AUDIT")
    print("=" * 80)
    test_df = pd.read_csv(Config.PHASE2_RESULTS / "test.csv")
    val_df = pd.read_csv(Config.PHASE2_RESULTS / "validation.csv")
    eye_test = test_df[test_df["modality"] == "Eye"]
    eye_val = val_df[val_df["modality"] == "Eye"]
    tf = get_val_transforms()

    for model_id in ["custom_cnn", "resnet18"]:
        m = get_custom_cnn(num_classes=2) if model_id == "custom_cnn" else get_resnet18_transfer_model(num_classes=2, freeze_backbone=True)
        chk_p = Config.MODELS_DIR / "deep_learning" / ("cnn/best_custom_cnn_eye.pth" if model_id == "custom_cnn" else "resnet18/best_resnet18_eye.pth")
        chk = torch.load(chk_p, map_location="cpu")
        m.load_state_dict(chk["model_state_dict"])
        m.eval()

        # Repeatability check across 5 runs of same image
        sample_p = Path(eye_test.iloc[0]["image_path"])
        with Image.open(sample_p) as im:
            t = tf(im.convert("RGB").resize((224, 224), Image.Resampling.BILINEAR)).unsqueeze(0)
        run_probs = []
        with torch.no_grad():
            for _ in range(5):
                run_probs.append(float(torch.softmax(m(t), dim=1)[0, 1].item()))
        max_repeat_diff = max(run_probs) - min(run_probs)

        for sname, sdf in [("Val", eye_val), ("Test", eye_test)]:
            yt, yp, yprob = [], [], []
            with torch.no_grad():
                for _, r in sdf.iterrows():
                    with Image.open(r["image_path"]) as im:
                        rgb = im.convert("RGB").resize((224, 224), Image.Resampling.BILINEAR)
                    p = torch.softmax(m(tf(rgb).unsqueeze(0)), dim=1)[0]
                    yt.append(int(r["target_binary"]))
                    yp.append(int(torch.argmax(p).item()))
                    yprob.append(float(p[1].item()))
            yt_a, yp_a, ypr_a = np.array(yt), np.array(yp), np.array(yprob)
            disagree = int(np.sum((yp_a == 1) != (ypr_a >= 0.5)))
            print(
                f"  {model_id:<12} {sname:<4}: Bal={balanced_accuracy_score(yt_a, yp_a):.3f} "
                f"Sens={recall_score(yt_a, yp_a):.3f} Spec={recall_score(yt_a, yp_a, pos_label=0):.3f} "
                f"AUC={roc_auc_score(yt_a, ypr_a):.3f} Brier={brier_score_loss(yt_a, ypr_a):.3f} "
                f"ECE={expected_calibration_error(yt_a, ypr_a):.3f} Disagree={disagree} RepeatDiff={max_repeat_diff:.1e}"
            )


def audit_dataset_shift_palm():
    print("\n" + "=" * 80)
    print("PHASE 7: PALM DATASET DISTRIBUTION CHECK (Palm_preprocessed vs dataset_cleaned)")
    print("=" * 80)
    palm_te = pd.read_csv(Config.PHASE3_RESULTS / "features" / "palm_test_features.csv")
    for ds_name, grp in palm_te.groupby("dataset"):
        an_cnt = int((grp["target_binary"] == 1).sum())
        no_cnt = int((grp["target_binary"] == 0).sum())
        mean_r = float(grp["rgb_r_mean"].mean())
        mean_g = float(grp["rgb_g_mean"].mean())
        mean_b = float(grp["rgb_b_mean"].mean())
        mean_v = float(grp["hsv_v_mean"].mean())
        print(f"  {ds_name:<18}: n={len(grp):>3} (Anemia={an_cnt:>2}, Non={no_cnt:>3}) | MeanRGB=({mean_r:.1f}, {mean_g:.1f}, {mean_b:.1f}) | MeanHSV_V={mean_v:.1f}")


if __name__ == "__main__":
    investigate_palm_dt()
    audit_all_ml_splits_and_calibration()
    audit_dl_models()
    audit_dataset_shift_palm()
