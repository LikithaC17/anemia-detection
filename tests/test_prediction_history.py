"""
End-to-End Test Suite for Persistent Prediction History, Snapshots,
Individual Delete, Delete All, Restart Persistence, Missing Artifacts, and DB Error Handling.
"""

import io
from pathlib import Path

import pandas as pd
import pytest

from app import app
from config import Config
from src.history_service import (
    delete_all_predictions,
    get_prediction_by_id,
    init_history_db,
    list_predictions,
)

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def isolated_history_client(tmp_path):
    db_file = tmp_path / "test_history.db"
    prev_db = app.config.get("HISTORY_DB_PATH")
    app.config["TESTING"] = True
    app.config["WTF_CSRF_ENABLED"] = False
    app.config["HISTORY_DB_PATH"] = db_file
    init_history_db(db_file)
    try:
        with app.test_client() as client:
            yield client, db_file
    finally:
        # Clean any generated test prediction folders created during this test
        for rec in list_predictions(db_path=db_file):
            pred_dir = Config.GENERATED_FOLDER / rec["prediction_id"]
            if pred_dir.exists():
                for child in pred_dir.glob("*"):
                    child.unlink(missing_ok=True)
                pred_dir.rmdir()
        if prev_db is not None:
            app.config["HISTORY_DB_PATH"] = prev_db
        else:
            app.config.pop("HISTORY_DB_PATH", None)


def _sample_bytes(modality_csv: str, class_label: str = "Anemia"):
    df = pd.read_csv(Config.PHASE2_RESULTS / "test.csv")
    row = df[(df["modality"] == modality_csv) & (df["class_label"] == class_label)].iloc[0]
    p = Path(row["image_path"])
    return p.read_bytes(), p.name


def test_navigation_contains_prediction_history_after_explainable_ai(isolated_history_client):
    client, _ = isolated_history_client
    html = client.get("/").data.decode("utf-8")
    nav_items = [">Home<", ">Prediction<", ">Dashboard<", ">Model Comparison<", ">Explainable AI<", ">Prediction History<"]
    positions = [html.index(item) for item in nav_items]
    assert positions == sorted(positions)
    assert ">About<" not in html


def test_empty_prediction_history_state(isolated_history_client):
    client, _ = isolated_history_client
    resp = client.get("/prediction_history")
    assert resp.status_code == 200
    html = resp.data.decode("utf-8")
    assert "No prediction history available. Upload an image to create your first prediction record." in html


def test_upload_and_camera_auto_save_immutable_snapshots_and_persistence(isolated_history_client):
    client, db_file = isolated_history_client
    palm_bytes, palm_name = _sample_bytes("Palm", "Anemia")
    eye_bytes, eye_name = _sample_bytes("Eye", "Non_Anemia")

    # 1. Upload Palm image -> Logistic Regression (no SHAP on Palm)
    r1 = client.post(
        "/predict",
        data={
            "modality": "palmar_pallor",
            "model_id": "logistic_regression",
            "input_method": "Upload",
            "image": (io.BytesIO(palm_bytes), palm_name),
        },
        headers={"X-Requested-With": "XMLHttpRequest"},
        content_type="multipart/form-data",
    )
    assert r1.status_code == 200
    j1 = r1.get_json()
    assert j1["history_saved"] is True
    pid1 = j1["prediction_id"]

    # 2. Upload Eye image -> Custom CNN (with Grad-CAM/LayerCAM)
    r2 = client.post(
        "/predict",
        data={
            "modality": "eye_conjunctiva",
            "model_id": "custom_cnn",
            "image": (io.BytesIO(eye_bytes), eye_name),
        },
        headers={"X-Requested-With": "XMLHttpRequest"},
        content_type="multipart/form-data",
    )
    assert r2.status_code == 200
    j2 = r2.get_json()
    assert j2["history_saved"] is True
    assert j2["input_method"] == "Upload"
    pid2 = j2["prediction_id"]
    assert pid1 != pid2

    # 3. Simulate app restart with a fresh test client reading same persistent SQLite DB
    with app.test_client() as fresh_client:
        hist_html = fresh_client.get("/prediction_history").data.decode("utf-8")
        assert pid1 in hist_html
        assert pid2 in hist_html
        assert "Palmar Pallor" in hist_html
        assert "Eye Conjunctiva" in hist_html
        assert "Camera Scan" not in hist_html

        # 4. Verify Record 1 detail page retained ORIGINAL Palm data (NOT overwritten by Eye prediction)
        d1_html = fresh_client.get(f"/prediction_history/{pid1}").data.decode("utf-8")
        assert "Section 1: Prediction Details" in d1_html
        assert "Section 2: Model Evaluation Snapshot" in d1_html
        assert "Section 3: Explainable AI" in d1_html
        assert "Palmar Pallor" in d1_html
        assert "Logistic Regression" in d1_html
        assert "Phase 5 Hold-Out Test Set" in d1_html
        assert "Explanation Unavailable" in d1_html
        assert "Custom CNN" not in d1_html  # Must not leak Record 2

        # 5. Verify Record 2 detail page shows Eye Custom CNN + Grad-CAM/LayerCAM
        d2_html = fresh_client.get(f"/prediction_history/{pid2}").data.decode("utf-8")
        assert "Custom CNN" in d2_html
        assert "Upload" in d2_html
        assert "gradcam_overlay.png" in d2_html
        assert "layercam_overlay.png" in d2_html


def test_individual_delete_and_delete_all_preserve_models_and_datasets(isolated_history_client):
    client, db_file = isolated_history_client
    eye_bytes, eye_name = _sample_bytes("Eye", "Anemia")
    palm_bytes, palm_name = _sample_bytes("Palm", "Non_Anemia")

    p1 = client.post(
        "/predict",
        data={"modality": "eye_conjunctiva", "model_id": "logistic_regression", "image": (io.BytesIO(eye_bytes), eye_name)},
        headers={"X-Requested-With": "XMLHttpRequest"},
        content_type="multipart/form-data",
    ).get_json()["prediction_id"]

    p2 = client.post(
        "/predict",
        data={"modality": "palmar_pallor", "model_id": "logistic_regression", "image": (io.BytesIO(palm_bytes), palm_name)},
        headers={"X-Requested-With": "XMLHttpRequest"},
        content_type="multipart/form-data",
    ).get_json()["prediction_id"]

    p1_dir = Config.GENERATED_FOLDER / p1
    p2_dir = Config.GENERATED_FOLDER / p2
    assert p1_dir.exists() and p2_dir.exists()

    # Delete Record 1 individually -> Record 1 artifacts removed, Record 2 untouched
    del_resp = client.post(
        f"/prediction_history/{p1}/delete",
        headers={"X-Requested-With": "XMLHttpRequest"},
    )
    assert del_resp.status_code == 200
    assert del_resp.get_json()["ok"] is True
    assert get_prediction_by_id(p1, db_path=db_file) is None
    assert not p1_dir.exists()
    assert get_prediction_by_id(p2, db_path=db_file) is not None
    assert p2_dir.exists()

    # Delete All WITHOUT explicit confirmation must fail
    bad_del_all = client.post(
        "/prediction_history/delete_all",
        headers={"X-Requested-With": "XMLHttpRequest"},
    )
    assert bad_del_all.status_code == 400
    assert get_prediction_by_id(p2, db_path=db_file) is not None

    # Delete All WITH confirmation clears all history & exclusively generated artifacts
    ok_del_all = client.post(
        "/prediction_history/delete_all",
        data={"confirm_delete_all": "true"},
        headers={"X-Requested-With": "XMLHttpRequest"},
    )
    assert ok_del_all.status_code == 200
    assert ok_del_all.get_json()["deleted_count"] == 1
    assert list_predictions(db_path=db_file) == []
    assert not p2_dir.exists()

    # Confirm empty state + untouched models, checkpoints, and Phase 5 reports
    empty_html = client.get("/prediction_history").data.decode("utf-8")
    assert "No prediction history available." in empty_html
    assert (Config.CLASSICAL_ML_DIR / "logistic_regression_palmar_pallor.joblib").is_file()
    assert (Config.MODELS_DIR / "deep_learning" / "cnn" / "best_custom_cnn_eye.pth").is_file()
    assert (Config.PHASE5_RESULTS / "reports" / "final_test_metrics.csv").is_file()


def test_missing_artifacts_and_db_error_graceful_handling(isolated_history_client):
    client, db_file = isolated_history_client
    eye_bytes, eye_name = _sample_bytes("Eye", "Anemia")

    pid = client.post(
        "/predict",
        data={"modality": "eye_conjunctiva", "model_id": "custom_cnn", "image": (io.BytesIO(eye_bytes), eye_name)},
        headers={"X-Requested-With": "XMLHttpRequest"},
        content_type="multipart/form-data",
    ).get_json()["prediction_id"]

    # Simulate deleted/missing files on disk while DB record exists
    for f in (Config.GENERATED_FOLDER / pid).glob("*"):
        f.unlink()

    hist_resp = client.get("/prediction_history")
    assert hist_resp.status_code == 200
    assert "Image file unavailable" in hist_resp.data.decode("utf-8")

    detail_resp = client.get(f"/prediction_history/{pid}")
    assert detail_resp.status_code == 200
    detail_html = detail_resp.data.decode("utf-8")
    assert "Original Image File Unavailable" in detail_html
    assert "artifact file is missing from storage" in detail_html

    # Clean up remaining row
    delete_all_predictions(db_path=db_file)

    # Simulate database error cleanly (pointing DB path to an existing directory)
    bad_dir = db_file.parent / "not_a_db_file"
    bad_dir.mkdir(exist_ok=True)
    app.config["HISTORY_DB_PATH"] = bad_dir
    err_resp = client.get("/prediction_history")
    assert err_resp.status_code == 200
    assert "temporarily unavailable" in err_resp.data.decode("utf-8")
