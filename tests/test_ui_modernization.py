"""
Security & Route Verification Suite for Refined Application
"""

from app import app
import pytest


@pytest.fixture
def client():
    app.config["TESTING"] = True
    app.config["WTF_CSRF_ENABLED"] = False
    with app.test_client() as client:
        yield client


def test_artifact_image_pr_curve_and_traversal_security(client):
    resp_ok = client.get("/artifact_image/phase5/precision_recall_curves/pr_curves_eye_conjunctiva.png")
    assert resp_ok.status_code == 200
    assert resp_ok.mimetype == "image/png"

    resp_csv = client.get("/artifact_image/phase5/reports/final_test_metrics.csv")
    assert resp_csv.status_code == 404

    resp_trav = client.get("/artifact_image/../../config.py")
    assert resp_trav.status_code == 404
