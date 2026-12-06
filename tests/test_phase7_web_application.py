"""
Automated Test Suite for AnemiaScan AI Web Application
Validates startup, 5-link navigation, About removal, empty states before prediction,
single-image classification across Eye, Palm, and Nail Beds, ANEMIC/NON-ANEMIC display,
post-prediction updates across Dashboard / Model Comparison / Explainable AI, and error handling.
"""

import io
from pathlib import Path
import pytest
import pandas as pd

from app import app
from config import Config

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def client():
    app.config["TESTING"] = True
    app.config["WTF_CSRF_ENABLED"] = False
    with app.test_client() as client:
        yield client


def _get_real_sample_bytes(modality_csv_name: str):
    df = pd.read_csv(WORKSPACE_ROOT / "results" / "phase2" / "test.csv")
    img_path = df[df["modality"] == modality_csv_name].iloc[0]["image_path"]
    with open(img_path, "rb") as f:
        return f.read(), Path(img_path).name


@pytest.fixture
def real_eye_image_bytes():
    return _get_real_sample_bytes("Eye")


@pytest.fixture
def real_palm_image_bytes():
    return _get_real_sample_bytes("Palm")


@pytest.fixture
def real_nail_image_bytes():
    return _get_real_sample_bytes("Nail Beds")


def test_flask_app_startup_and_config():
    assert app is not None
    assert app.config["SECRET_KEY"] is not None
    assert app.config["MAX_CONTENT_LENGTH"] == 16 * 1024 * 1024
    assert "eye_conjunctiva" in Config.SUPPORTED_MODALITIES
    assert "palmar_pallor" in Config.SUPPORTED_MODALITIES
    assert "nail_beds" in Config.SUPPORTED_MODALITIES


def test_home_page_concise_and_no_about_nav(client):
    response = client.get("/")
    assert response.status_code == 200
    html = response.data.decode("utf-8")
    assert "AnemiaScan AI" in html
    assert "AI-Based Anemia Detection Using Image Processing, Machine Learning, Deep Learning and Explainable AI" in html
    assert "Eye" in html and "Palm" in html and "Nail" in html
    assert "Start Image Analysis" in html
    # Exactly 5 nav links, no About link
    assert ">Home<" in html
    assert ">Prediction<" in html
    assert ">Dashboard<" in html
    assert ">Model Comparison<" in html
    assert ">Explainable AI<" in html
    assert ">About<" not in html


def test_about_route_removed(client):
    response = client.get("/about")
    assert response.status_code == 404


def test_prediction_page_response(client):
    response = client.get("/prediction")
    assert response.status_code == 200
    html = response.data.decode("utf-8")
    assert "Image Analysis &amp; Anemia Prediction" in html or "Image Analysis & Anemia Prediction" in html
    assert "Select Configuration" in html
    assert "upload-dropzone" in html
    assert "modality-select" in html
    assert "model-select" in html


def test_empty_states_before_prediction(client):
    dash_html = client.get("/dashboard").data.decode("utf-8")
    assert "Upload and analyze an image to view prediction results and analysis." in dash_html

    comp_html = client.get("/model_comparison").data.decode("utf-8")
    assert "Upload and analyze an image to view compatible model comparisons." in comp_html

    xai_html = client.get("/explainable_ai").data.decode("utf-8")
    assert "Upload and analyze an image to view Explainable AI visualizations." in xai_html


def test_invalid_file_rejection_and_clears_stale_state(client, real_eye_image_bytes):
    # First succeed with a valid prediction
    img_bytes, filename = real_eye_image_bytes
    ok_resp = client.post(
        "/predict",
        data={"image": (io.BytesIO(img_bytes), filename), "modality": "eye_conjunctiva", "model_id": "knn"},
        content_type="multipart/form-data",
    )
    assert ok_resp.status_code == 200

    # Next upload an invalid format -> should reject AND clear stale state
    bad_resp = client.post(
        "/predict",
        data={"image": (io.BytesIO(b"dummy"), "report.txt"), "modality": "eye_conjunctiva", "model_id": "knn"},
        content_type="multipart/form-data",
        follow_redirects=True,
    )
    assert bad_resp.status_code == 200
    assert "Unsupported file format" in bad_resp.data.decode("utf-8")

    # Dashboard must revert to empty state rather than showing stale results
    dash_after_fail = client.get("/dashboard").data.decode("utf-8")
    assert "Upload and analyze an image to view prediction results and analysis." in dash_after_fail


def test_corrupt_image_and_incompatible_model_rejection(client, real_eye_image_bytes):
    resp_corrupt = client.post(
        "/predict",
        data={"image": (io.BytesIO(b"not-an-image"), "fake.png"), "modality": "eye_conjunctiva", "model_id": "resnet18"},
        content_type="multipart/form-data",
        follow_redirects=True,
    )
    assert "Corrupted or unreadable image" in resp_corrupt.data.decode("utf-8")

    img_bytes, filename = real_eye_image_bytes
    resp_incompat = client.post(
        "/predict",
        data={"image": (io.BytesIO(img_bytes), filename), "modality": "palmar_pallor", "model_id": "resnet18"},
        content_type="multipart/form-data",
        follow_redirects=True,
    )
    assert "not available" in resp_incompat.data.decode("utf-8")


def test_eye_resnet18_updates_prediction_dashboard_comparison_xai(client, real_eye_image_bytes):
    img_bytes, filename = real_eye_image_bytes
    resp = client.post(
        "/predict",
        data={"image": (io.BytesIO(img_bytes), filename), "modality": "eye_conjunctiva", "model_id": "resnet18"},
        content_type="multipart/form-data",
    )
    assert resp.status_code == 200
    pred_html = resp.data.decode("utf-8")
    assert "ANEMIC" in pred_html  # matches ANEMIC or NON-ANEMIC
    assert "Pretrained ResNet-18" in pred_html

    # Dashboard updated + movable controls present
    dash_html = client.get("/dashboard").data.decode("utf-8")
    assert "analytics-dashboard-grid" in dash_html
    assert "Customize Dashboard" in dash_html
    assert "Save Layout" in dash_html
    assert "Reset Layout" in dash_html
    assert "Pretrained ResNet-18" in dash_html
    assert "cm_eye_conjunctiva_resnet18.png" in dash_html

    # Model comparison strictly scoped to Eye Conjunctiva (7 models)
    comp_html = client.get("/model_comparison").data.decode("utf-8")
    assert "Eye Conjunctiva (7 Compatible Models)" in comp_html
    assert "ResNet-18" in comp_html
    assert "Custom CNN" in comp_html

    # Explainable AI shows ResNet-18 Grad-CAM + LayerCAM + Guided Backprop
    xai_html = client.get("/explainable_ai").data.decode("utf-8")
    assert "gradcam_overlay.png" in xai_html
    assert "layercam_overlay.png" in xai_html
    assert "guided_backprop.png" in xai_html


def test_eye_classical_ml_shap_updates_xai(client, real_eye_image_bytes):
    img_bytes, filename = real_eye_image_bytes
    resp = client.post(
        "/predict",
        data={"image": (io.BytesIO(img_bytes), filename), "modality": "eye_conjunctiva", "model_id": "random_forest"},
        content_type="multipart/form-data",
    )
    assert resp.status_code == 200
    xai_html = client.get("/explainable_ai").data.decode("utf-8")
    assert "shap_waterfall.png" in xai_html
    assert "SHAP Feature Contributions" in xai_html


def test_palm_single_image_classification_and_modality_scoping(client, real_palm_image_bytes):
    img_bytes, filename = real_palm_image_bytes
    resp = client.post(
        "/predict",
        data={"image": (io.BytesIO(img_bytes), filename), "modality": "palmar_pallor", "model_id": "logistic_regression"},
        content_type="multipart/form-data",
    )
    assert resp.status_code == 200
    pred_html = resp.data.decode("utf-8")
    assert "ANEMIC" in pred_html
    assert "Palmar Pallor" in pred_html

    # Model Comparison shows ONLY 5 Palm models (not Deep Learning Eye models!)
    comp_html = client.get("/model_comparison").data.decode("utf-8")
    assert "Palmar Pallor (5 Compatible Models)" in comp_html
    assert "ResNet-18" not in comp_html

    # Explainable AI explains unavailability cleanly without fake plots
    xai_html = client.get("/explainable_ai").data.decode("utf-8")
    assert "Explainability Not Supported for Palmar Pallor" in xai_html


def test_nail_beds_single_image_classification_and_modality_scoping(client, real_nail_image_bytes):
    img_bytes, filename = real_nail_image_bytes
    resp = client.post(
        "/predict",
        data={"image": (io.BytesIO(img_bytes), filename), "modality": "nail_beds", "model_id": "random_forest"},
        content_type="multipart/form-data",
    )
    assert resp.status_code == 200
    pred_html = resp.data.decode("utf-8")
    assert "ANEMIC" in pred_html
    assert "Nail Beds" in pred_html

    # Model Comparison shows ONLY 5 Nail Beds models
    comp_html = client.get("/model_comparison").data.decode("utf-8")
    assert "Nail Beds (5 Compatible Models)" in comp_html
    assert "ResNet-18" not in comp_html

    # Dashboard shows Nail Beds CM
    dash_html = client.get("/dashboard").data.decode("utf-8")
    assert "cm_nail_beds_random_forest.png" in dash_html


def test_error_handling_404(client):
    response = client.get("/nonexistent_page")
    assert response.status_code == 404
    html = response.data.decode("utf-8")
    assert "Error 404" in html
    assert "Page Not Found" in html
