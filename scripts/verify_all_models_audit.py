"""
Forensic Verification & Parity Audit Across All 17 Trained Models and 3 Modalities.
Compares direct training-compatible inference (Test A) vs Flask /predict & inference_service (Test B),
verifies checkpoints, class mappings, scalers, preprocessing, feature order, XAI execution,
and genuine error patterns across train/validation/test manifests.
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


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def inspect_checkpoints():
    print("\n=== 1. CHECKPOINT & MODEL ARTIFACT AUDIT ===")
    dl_pairs = [
        ("Custom CNN (models/)", Config.MODELS_DIR / "deep_learning" / "cnn" / "best_custom_cnn_eye.pth"),
        ("Custom CNN (phase4/)", Config.PHASE4_RESULTS / "checkpoints" / "best_custom_cnn.pth"),
        ("ResNet-18 (models/)", Config.MODELS_DIR / "deep_learning" / "resnet18" / "best_resnet18_eye.pth"),
        ("ResNet-18 (phase4/)", Config.PHASE4_RESULTS / "checkpoints" / "best_resnet18.pth"),
    ]
    for label, p in dl_pairs:
        if not p.exists():
            print(f"  MISSING: {label} -> {p}")
            continue
        chk = torch.load(p, map_location="cpu")
        keys = list(chk.keys()) if isinstance(chk, dict) else ["raw"]
        epoch = chk.get("epoch") if isinstance(chk, dict) else None
        bal_acc = chk.get("val_bal_acc") if isinstance(chk, dict) else None
        print(f"  {label}: size={p.stat().st_size:,}B sha256={sha256_file(p)[:16]}... keys={keys} epoch={epoch} val_bal_acc={bal_acc}")

    print("\n  Classical ML .joblib files:")
    for p in sorted(Config.CLASSICAL_ML_DIR.glob("*.joblib")):
        obj = joblib.load(p)
        steps = list(obj.named_steps.keys()) if hasattr(obj, "named_steps") else ["estimator_only"]
        classes = getattr(obj, "classes_", None)
        n_feats = getattr(obj, "n_features_in_", None)
        print(f"  {p.name:<38} type={type(obj).__name__:<18} steps={steps} classes_={list(classes) if classes is not None else None} n_features_in_={n_feats}")


def inspect_feature_parity():
    print("\n=== 2. FEATURE VECTOR ORDER & EXTRACTOR PARITY ===")
    with open(Config.PHASE3_RESULTS / "features" / "feature_names.json", "r", encoding="utf-8") as f:
        saved_names = json.load(f)["feature_names"]

    mod_csvs = {
        "Eye": Config.PHASE3_RESULTS / "features" / "eye_test_features.csv",
        "Palm": Config.PHASE3_RESULTS / "features" / "palm_test_features.csv",
        "Nail Beds": Config.PHASE3_RESULTS / "features" / "nail_beds_test_features.csv",
    }
    for mod, csv_path in mod_csvs.items():
        df = pd.read_csv(csv_path)
        row = df.iloc[0]
        img_path = Path(row["image_path"])
        with Image.open(img_path) as pil_img:
            img_rgb = np.array(pil_img.convert("RGB"), dtype=np.uint8)
        cf, cn = extract_color_features(img_rgb)
        tf, tn = extract_texture_features(img_rgb)
        vec = np.concatenate([cf, tf])
        names = cn + tn
        name_match = (names == saved_names)
        saved_vec = row[saved_names].values.astype(np.float64)
        max_diff = float(np.max(np.abs(vec.astype(np.float64) - saved_vec)))
        print(f"  {mod:<10}: len={len(vec)} name_order_match={name_match} max_abs_diff_vs_phase3_csv={max_diff:.3e}")


def direct_predict_ml(mod_key: str, model_id: str, img_path: Path):
    with open(Config.PHASE3_RESULTS / "features" / "feature_names.json", "r", encoding="utf-8") as f:
        f_names = json.load(f)["feature_names"]
    model = joblib.load(Config.CLASSICAL_ML_DIR / f"{model_id}_{mod_key}.joblib")
    with Image.open(img_path) as pil_img:
        img_rgb = np.array(pil_img.convert("RGB"), dtype=np.uint8)
    cf, cn = extract_color_features(img_rgb)
    tf, tn = extract_texture_features(img_rgb)
    feat_map = dict(zip(cn + tn, np.concatenate([cf, tf])))
    X = np.array([[feat_map[name] for name in f_names]], dtype=np.float64)
    pred = int(model.predict(X)[0])
    probs = model.predict_proba(X)[0]
    classes = list(model.classes_)
    idx_anemia = classes.index(1)
    idx_non = classes.index(0)
    return pred, round(float(probs[idx_anemia]), 4), round(float(probs[idx_non]), 4)


def direct_predict_dl(model_id: str, img_path: Path):
    if model_id == "custom_cnn":
        model = get_custom_cnn(num_classes=2)
        chk = torch.load(Config.MODELS_DIR / "deep_learning" / "cnn" / "best_custom_cnn_eye.pth", map_location="cpu")
    else:
        model = get_resnet18_transfer_model(num_classes=2, freeze_backbone=True)
        chk = torch.load(Config.MODELS_DIR / "deep_learning" / "resnet18" / "best_resnet18_eye.pth", map_location="cpu")
    model.load_state_dict(chk["model_state_dict"])
    model.eval()
    with Image.open(img_path) as pil_img:
        img_rgb = pil_img.convert("RGB").resize((224, 224), Image.Resampling.BILINEAR)
    tensor = get_val_transforms()(img_rgb).unsqueeze(0)
    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1)[0]
        pred = int(torch.argmax(probs).item())
        return pred, round(float(probs[1].item()), 4), round(float(probs[0].item()), 4)


def test_direct_vs_flask_parity():
    print("\n=== 3. DIRECT (TEST A) vs FLASK /predict (TEST B) PARITY AUDIT ===")
    mod_to_csv = {
        "eye_conjunctiva": "Eye",
        "palmar_pallor": "Palm",
        "nail_beds": "Nail Beds",
    }
    test_df = pd.read_csv(Config.PHASE2_RESULTS / "test.csv")
    val_df = pd.read_csv(Config.PHASE2_RESULTS / "validation.csv")
    train_df = pd.read_csv(Config.PHASE2_RESULTS / "train.csv")

    app.config["TESTING"] = True
    mismatches = 0
    errors = 0
    xai_issues = 0
    total = 0

    with app.test_client() as client:
        for mod_key, mod_info in Config.SUPPORTED_MODALITIES.items():
            csv_mod = mod_to_csv[mod_key]
            # 2 Anemia + 2 Non_Anemia from test.csv, plus 1 Anemia from val.csv and 1 from train.csv
            anemia_test = test_df[(test_df["modality"] == csv_mod) & (test_df["class_label"] == "Anemia")].head(2)
            non_test = test_df[(test_df["modality"] == csv_mod) & (test_df["class_label"] == "Non_Anemia")].head(2)
            anemia_val = val_df[(val_df["modality"] == csv_mod) & (val_df["class_label"] == "Anemia")].head(1)
            anemia_train = train_df[(train_df["modality"] == csv_mod) & (train_df["class_label"] == "Anemia")].head(1)
            samples = pd.concat([anemia_test, non_test, anemia_val, anemia_train], ignore_index=True)

            for model_id, model_meta in mod_info["models"].items():
                correct = 0
                for _, row in samples.iterrows():
                    total += 1
                    img_path = Path(row["image_path"])
                    true_label = row["class_label"]
                    true_bin = int(row["target_binary"])
                    # Test A
                    if model_meta["type"] == "Deep Learning":
                        pred_a, prob_a, _ = direct_predict_dl(model_id, img_path)
                    else:
                        pred_a, prob_a, _ = direct_predict_ml(mod_key, model_id, img_path)

                    # Test B
                    with open(img_path, "rb") as f:
                        img_bytes = f.read()
                    resp = client.post(
                        "/predict",
                        data={
                            "modality": mod_key,
                            "model_id": model_id,
                            "image": (io.BytesIO(img_bytes), img_path.name),
                        },
                        headers={"X-Requested-With": "XMLHttpRequest"},
                        content_type="multipart/form-data",
                    )
                    if resp.status_code != 200:
                        errors += 1
                        print(f"  ERROR HTTP {resp.status_code}: {mod_key}/{model_id} on {img_path.name} -> {resp.get_json()}")
                        continue
                    payload = resp.get_json()
                    res = payload["result"]
                    pred_b = int(res["class_index"])
                    prob_b = float(res["prob_anemia"])

                    xai_ok = True
                    xai_msg = "n/a"
                    if model_meta["type"] == "Deep Learning":
                        xai_ok = bool(payload.get("dl_xai"))
                        xai_msg = "dl_cam" if xai_ok else "dl_cam_missing"
                    elif model_meta.get("supports_shap"):
                        ml_xai = payload.get("ml_xai") or {}
                        xai_ok = bool(ml_xai.get("available"))
                        xai_msg = "shap_ok" if xai_ok else f"shap_fail:{ml_xai.get('reason')}"

                    parity = (pred_a == pred_b) and (abs(prob_a - prob_b) <= 1e-4)
                    if not parity:
                        mismatches += 1
                        print(f"  PARITY MISMATCH: {mod_key}/{model_id} {img_path.name} | Direct=({pred_a},{prob_a}) vs Flask=({pred_b},{prob_b})")
                    if not xai_ok:
                        xai_issues += 1
                        print(f"  XAI ISSUE: {mod_key}/{model_id} {img_path.name} -> {xai_msg}")

    print(f"  Total pairs checked={total} | Parity mismatches={mismatches} | HTTP errors={errors} | XAI issues={xai_issues}")


def inspect_test_error_rates():
    print("\n=== 4. GENUINE MODEL PREDICTION RATES ON VERIFIED TEST SET SAMPLES ===")
    mod_to_csv = {"eye_conjunctiva": "Eye", "palmar_pallor": "Palm", "nail_beds": "Nail Beds"}
    feat_files = {
        "eye_conjunctiva": Config.PHASE3_RESULTS / "features" / "eye_test_features.csv",
        "palmar_pallor": Config.PHASE3_RESULTS / "features" / "palm_test_features.csv",
        "nail_beds": Config.PHASE3_RESULTS / "features" / "nail_beds_test_features.csv",
    }
    with open(Config.PHASE3_RESULTS / "features" / "feature_names.json", "r", encoding="utf-8") as f:
        f_names = json.load(f)["feature_names"]

    for mod_key, mod_info in Config.SUPPORTED_MODALITIES.items():
        df = pd.read_csv(feat_files[mod_key])
        anemia_df = df[df["target_binary"] == 1]
        non_df = df[df["target_binary"] == 0]
        X_an = anemia_df[f_names].values
        X_no = non_df[f_names].values
        print(f"\n  Modality={mod_info['display_name']} (Test Anemia={len(anemia_df)}, Non_Anemia={len(non_df)})")
        for model_id, model_meta in mod_info["models"].items():
            if model_meta["type"] == "Classical ML":
                m = joblib.load(Config.CLASSICAL_ML_DIR / f"{model_id}_{mod_key}.joblib")
                an_preds = m.predict(X_an)
                no_preds = m.predict(X_no)
                tp = int(np.sum(an_preds == 1))
                fn = int(np.sum(an_preds == 0))
                tn = int(np.sum(no_preds == 0))
                fp = int(np.sum(no_preds == 1))
                probs_an = m.predict_proba(X_an)[:, 1]
                print(f"    {model_meta['name']:<30}: TP={tp:>2}/{len(anemia_df):<2} FN={fn:>2} | TN={tn:>3}/{len(non_df):<3} FP={fp:>3} | MeanP(Anemia|TrueAnemia)={np.mean(probs_an):.3f} Max={np.max(probs_an):.3f}")


if __name__ == "__main__":
    inspect_checkpoints()
    inspect_feature_parity()
    test_direct_vs_flask_parity()
    inspect_test_error_rates()
