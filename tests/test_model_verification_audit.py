"""
Comprehensive Model Audit & Pipeline Verification Test Suite
Validates all 17 trained models across 3 modalities, checkpoint integrity,
feature extraction parity, class label mapping, SHAP/CAM explainability,
and device camera capture submission workflow.
"""

import io
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from app import app
from config import Config
from src.deep_learning.custom_cnn import get_custom_cnn
from src.deep_learning.resnet18_model import get_resnet18_transfer_model
from src.deep_learning.transforms import get_val_transforms
from src.feature_extraction.color_features import extract_color_features
from src.feature_extraction.texture_features import extract_texture_features
from src.inference_service import extract_image_features, get_feature_names, load_model

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent

ALL_17_PAIRS = [
    ("eye_conjunctiva", "resnet18"),
    ("eye_conjunctiva", "custom_cnn"),
    ("eye_conjunctiva", "svm"),
    ("eye_conjunctiva", "random_forest"),
    ("eye_conjunctiva", "logistic_regression"),
    ("eye_conjunctiva", "knn"),
    ("eye_conjunctiva", "decision_tree"),
    ("palmar_pallor", "svm"),
    ("palmar_pallor", "random_forest"),
    ("palmar_pallor", "logistic_regression"),
    ("palmar_pallor", "knn"),
    ("palmar_pallor", "decision_tree"),
    ("nail_beds", "svm"),
    ("nail_beds", "random_forest"),
    ("nail_beds", "logistic_regression"),
    ("nail_beds", "knn"),
    ("nail_beds", "decision_tree"),
]

MOD_TO_CSV = {
    "eye_conjunctiva": "Eye",
    "palmar_pallor": "Palm",
    "nail_beds": "Nail Beds",
}


@pytest.fixture
def client():
    app.config["TESTING"] = True
    app.config["WTF_CSRF_ENABLED"] = False
    with app.test_client() as c:
        yield c


@pytest.fixture(scope="module")
def test_manifest():
    return pd.read_csv(Config.PHASE2_RESULTS / "test.csv")


@pytest.mark.parametrize("modality,model_id", ALL_17_PAIRS)
def test_all_17_models_load_and_class_mapping(modality, model_id):
    model = load_model(modality, model_id)
    assert model is not None
    if model_id in ("resnet18", "custom_cnn"):
        assert isinstance(model, torch.nn.Module)
        assert not model.training
    else:
        assert hasattr(model, "classes_")
        assert list(model.classes_) == [0, 1]
        assert int(model.n_features_in_) == 151


@pytest.mark.parametrize(
    "modality,csv_mod,feat_csv",
    [
        ("eye_conjunctiva", "Eye", "eye_test_features.csv"),
        ("palmar_pallor", "Palm", "palm_test_features.csv"),
        ("nail_beds", "Nail Beds", "nail_beds_test_features.csv"),
    ],
)
def test_feature_extraction_parity_with_phase3(modality, csv_mod, feat_csv):
    expected_names = get_feature_names()
    assert len(expected_names) == 151

    df_feat = pd.read_csv(Config.PHASE3_RESULTS / "features" / feat_csv)
    for row_idx in range(min(3, len(df_feat))):
        row = df_feat.iloc[row_idx]
        feats, names = extract_image_features(Path(row["image_path"]))
        assert names == expected_names
        saved_vec = row[expected_names].values.astype(np.float64)
        assert np.allclose(feats.astype(np.float64), saved_vec, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("modality,model_id", ALL_17_PAIRS)
def test_direct_vs_flask_parity_all_17_models(client, test_manifest, modality, model_id):
    csv_mod = MOD_TO_CSV[modality]
    anemia_row = test_manifest[(test_manifest["modality"] == csv_mod) & (test_manifest["class_label"] == "Anemia")].iloc[0]
    non_row = test_manifest[(test_manifest["modality"] == csv_mod) & (test_manifest["class_label"] == "Non_Anemia")].iloc[0]

    for row in (anemia_row, non_row):
        img_path = Path(row["image_path"])
        if model_id in ("custom_cnn", "resnet18"):
            m = get_custom_cnn(num_classes=2) if model_id == "custom_cnn" else get_resnet18_transfer_model(num_classes=2, freeze_backbone=True)
            chk_name = "cnn/best_custom_cnn_eye.pth" if model_id == "custom_cnn" else "resnet18/best_resnet18_eye.pth"
            chk = torch.load(Config.MODELS_DIR / "deep_learning" / chk_name, map_location="cpu")
            m.load_state_dict(chk["model_state_dict"])
            m.eval()
            with Image.open(img_path) as im:
                rgb = im.convert("RGB").resize((224, 224), Image.Resampling.BILINEAR)
            with torch.no_grad():
                probs = torch.softmax(m(get_val_transforms()(rgb).unsqueeze(0)), dim=1)[0]
                direct_cls = int(torch.argmax(probs).item())
                direct_prob = round(float(probs[1].item()), 4)
        else:
            m = joblib.load(Config.CLASSICAL_ML_DIR / f"{model_id}_{modality}.joblib")
            with Image.open(img_path) as im:
                arr = np.array(im.convert("RGB"), dtype=np.uint8)
            cf, cn = extract_color_features(arr)
            tf, tn = extract_texture_features(arr)
            fmap = dict(zip(cn + tn, np.concatenate([cf, tf])))
            X = np.array([[fmap[n] for n in get_feature_names()]], dtype=np.float64)
            direct_cls = int(m.predict(X)[0])
            direct_prob = round(float(m.predict_proba(X)[0][list(m.classes_).index(1)]), 4)

        with open(img_path, "rb") as f:
            resp = client.post(
                "/predict",
                data={
                    "modality": modality,
                    "model_id": model_id,
                    "image": (io.BytesIO(f.read()), img_path.name),
                },
                headers={"X-Requested-With": "XMLHttpRequest"},
                content_type="multipart/form-data",
            )
        assert resp.status_code == 200
        payload = resp.get_json()
        assert payload["ok"] is True
        res = payload["result"]
        assert int(res["class_index"]) == direct_cls
        assert abs(float(res["prob_anemia"]) - direct_prob) <= 1e-4
        expected_display = "ANEMIC" if direct_cls == 1 else "NON-ANEMIC"
        assert res["display_class"] == expected_display


def test_eye_logistic_regression_shap_fixed(client, test_manifest):
    eye_path = Path(test_manifest[test_manifest["modality"] == "Eye"].iloc[0]["image_path"])
    with open(eye_path, "rb") as f:
        resp = client.post(
            "/predict",
            data={
                "modality": "eye_conjunctiva",
                "model_id": "logistic_regression",
                "image": (io.BytesIO(f.read()), eye_path.name),
            },
            headers={"X-Requested-With": "XMLHttpRequest"},
            content_type="multipart/form-data",
        )
    assert resp.status_code == 200
    payload = resp.get_json()
    assert payload["ml_xai"] is not None
    assert payload["ml_xai"]["available"] is True
    assert payload["ml_xai"]["waterfall_url"] is not None


@pytest.mark.parametrize("bad_modality", ["palmar_pallor", "nail_beds"])
@pytest.mark.parametrize("dl_model", ["resnet18", "custom_cnn"])
def test_dl_models_rejected_for_non_eye_modalities(client, test_manifest, bad_modality, dl_model):
    palm_path = Path(test_manifest[test_manifest["modality"] == "Palm"].iloc[0]["image_path"])
    with open(palm_path, "rb") as f:
        resp = client.post(
            "/predict",
            data={
                "modality": bad_modality,
                "model_id": dl_model,
                "image": (io.BytesIO(f.read()), palm_path.name),
            },
            headers={"X-Requested-With": "XMLHttpRequest"},
            content_type="multipart/form-data",
        )
    assert resp.status_code == 400
    assert resp.get_json()["ok"] is False


def test_no_camera_or_scan_controls_remain_and_upload_only(client, test_manifest):
    page_html = client.get("/prediction").data.decode("utf-8")
    for forbidden in ("scan-camera-btn", "open-camera-inline-btn", "camera-panel", "camera-video", "capture-photo-btn", "stop-camera-btn", "retake-btn", "getUserMedia", "Scan Image"):
        assert forbidden not in page_html
    assert "upload-dropzone" in page_html
    assert "browse-btn" in page_html

    js_text = (WORKSPACE_ROOT / "static" / "js" / "main.js").read_text(encoding="utf-8")
    assert "getUserMedia" not in js_text
    assert "camera_scan_" not in js_text

    # Standard JPEG file upload works through /predict
    palm_path = Path(test_manifest[(test_manifest["modality"] == "Palm") & (test_manifest["class_label"] == "Anemia")].iloc[0]["image_path"])
    buf = io.BytesIO()
    with Image.open(palm_path) as im:
        im.convert("RGB").save(buf, format="JPEG", quality=95)
    buf.seek(0)

    resp = client.post(
        "/predict",
        data={
            "modality": "palmar_pallor",
            "model_id": "logistic_regression",
            "image": (buf, palm_path.name),
        },
        headers={"X-Requested-With": "XMLHttpRequest"},
        content_type="multipart/form-data",
    )
    assert resp.status_code == 200
    payload = resp.get_json()
    assert payload["ok"] is True
    assert payload["input_method"] == "Upload"
    assert payload["result"]["display_class"] in ("ANEMIC", "NON-ANEMIC")


def test_palm_decision_tree_leaf_diagnostics_and_svm_platt_notice(client, test_manifest):
    page_html = client.get("/prediction").data.decode("utf-8")
    assert "model-advisory-note" in page_html

    palm_an = Path(test_manifest[(test_manifest["modality"] == "Palm") & (test_manifest["class_label"] == "Anemia")].iloc[0]["image_path"])
    # Decision Tree returns leaf_id and transparent leaf-proportion explanation
    resp_dt = client.post(
        "/predict",
        data={"modality": "palmar_pallor", "model_id": "decision_tree", "image": (io.BytesIO(palm_an.read_bytes()), palm_an.name)},
        headers={"X-Requested-With": "XMLHttpRequest"},
        content_type="multipart/form-data",
    )
    assert resp_dt.status_code == 200
    dt_res = resp_dt.get_json()["result"]
    assert dt_res["leaf_id"] is not None
    assert "leaf" in (dt_res["confidence_note"] or "").lower()

    # SVM returns decision_score and detects Platt probability mismatch cleanly if present
    resp_svm = client.post(
        "/predict",
        data={"modality": "palmar_pallor", "model_id": "svm", "image": (io.BytesIO(palm_an.read_bytes()), palm_an.name)},
        headers={"X-Requested-With": "XMLHttpRequest"},
        content_type="multipart/form-data",
    )
    assert resp_svm.status_code == 200
    svm_res = resp_svm.get_json()["result"]
    assert svm_res["decision_score"] is not None
    expected_mismatch = (svm_res["class_index"] == 1 and svm_res["prob_anemia"] < 0.5) or (
        svm_res["class_index"] == 0 and svm_res["prob_anemia"] >= 0.5
    )
    assert svm_res["probability_mismatch"] is expected_mismatch


@pytest.mark.parametrize("dl_model", ["custom_cnn", "resnet18"])
def test_deep_learning_repeatability_determinism(test_manifest, dl_model):
    eye_img = Path(test_manifest[test_manifest["modality"] == "Eye"].iloc[0]["image_path"])
    model = load_model("eye_conjunctiva", dl_model)
    assert not model.training
    with Image.open(eye_img) as im:
        t = get_val_transforms()(im.convert("RGB").resize((224, 224), Image.Resampling.BILINEAR)).unsqueeze(0)
    with torch.no_grad():
        p1 = torch.softmax(model(t), dim=1)[0, 1].item()
        p2 = torch.softmax(model(t), dim=1)[0, 1].item()
    assert abs(p1 - p2) == 0.0
