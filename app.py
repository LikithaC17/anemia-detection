"""
Flask Web Application for AI-Based Anemia Detection
Integrates trained Classical ML and Deep Learning models with real-time Explainable AI (SHAP & LayerCAM).

Author: Senior Machine Learning & Deep Learning Engineer
Project: AI-Based Anemia Detection Using Image Processing, ML, DL, and XAI
"""

import os
import sys
import uuid
import sqlite3
from pathlib import Path
from datetime import datetime
from typing import Dict, Any, Optional

from flask import (
    Flask, render_template, request, redirect, url_for, flash, abort, jsonify, session, send_from_directory
)
from PIL import Image

# Ensure workspace root is in path
WORKSPACE_ROOT = Path(__file__).resolve().parent
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from config import Config
from src.inference_service import (
    load_model,
    extract_image_features,
    predict_classical_ml,
    predict_deep_learning,
    explain_deep_learning,
    explain_classical_ml
)
from src.dashboard_data import get_analytics_data
from src.history_service import (
    init_history_db,
    save_prediction_record,
    list_predictions,
    get_prediction_by_id,
    delete_prediction_by_id,
    delete_all_predictions,
)

_ALLOWED_ARTIFACT_PREFIXES = (
    "phase5/precision_recall_curves/",
    "phase5/roc_curves/",
    "phase5/charts/",
)

app = Flask(__name__)
app.config.from_object(Config)

# Ensure upload, generated, and history database folders exist
Config.UPLOAD_FOLDER.mkdir(parents=True, exist_ok=True)
Config.GENERATED_FOLDER.mkdir(parents=True, exist_ok=True)
try:
    init_history_db(app.config.get("HISTORY_DB_PATH"))
except sqlite3.Error as db_err:
    app.logger.warning(f"Prediction history DB init warning: {db_err}")


def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in Config.ALLOWED_EXTENSIONS


def is_valid_image(file_stream) -> bool:
    try:
        file_stream.seek(0)
        with Image.open(file_stream) as img:
            img.verify()
        file_stream.seek(0)
        return True
    except Exception:
        return False


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/prediction")
def prediction():
    if request.args.get("reset") == "1":
        session.pop("latest_prediction", None)
    latest_pred = session.get("latest_prediction")
    return render_template(
        "prediction.html",
        modalities=Config.SUPPORTED_MODALITIES,
        latest_prediction=latest_pred,
    )


def _predict_error_response(message: str, is_ajax: bool):
    # Clear stale prediction so a failed upload never leaves prior results visible
    session.pop("latest_prediction", None)
    if is_ajax:
        return jsonify({"ok": False, "error": message}), 400
    flash(message, "error")
    return redirect(url_for("prediction"))


@app.route("/predict", methods=["POST"])
def predict():
    is_ajax = request.headers.get("X-Requested-With") == "XMLHttpRequest"

    # 1. Validate file presence
    if "image" not in request.files:
        return _predict_error_response("No image file provided in request.", is_ajax)

    file = request.files["image"]
    if file.filename == "":
        return _predict_error_response("No image selected. Please choose a valid image file.", is_ajax)

    if not allowed_file(file.filename):
        return _predict_error_response("Unsupported file format! Please upload a valid JPG, JPEG, or PNG image.", is_ajax)

    if not is_valid_image(file.stream):
        return _predict_error_response("Corrupted or unreadable image file! Please choose a valid image.", is_ajax)

    # 2. Validate modality & model selection
    modality = request.form.get("modality", "eye_conjunctiva")
    model_id = request.form.get("model_id", "")

    if modality not in Config.SUPPORTED_MODALITIES:
        return _predict_error_response(f"Invalid modality selected: '{modality}'", is_ajax)

    modality_info = Config.SUPPORTED_MODALITIES[modality]
    if not model_id:
        # Default to the first compatible model for that modality if omitted
        model_id = next(iter(modality_info["models"].keys()))

    if model_id not in modality_info["models"]:
        return _predict_error_response(
            f"Model '{model_id}' is not available for modality '{modality_info['display_name']}'.",
            is_ajax,
        )

    model_metadata = modality_info["models"][model_id]
    model_name = model_metadata["name"]
    model_type = model_metadata["type"]

    # 3. Save uploaded image safely
    prediction_id = uuid.uuid4().hex[:16]
    timestamp_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    input_method = "Upload"

    pred_gen_dir = Config.GENERATED_FOLDER / prediction_id
    pred_gen_dir.mkdir(parents=True, exist_ok=True)

    orig_ext = file.filename.rsplit(".", 1)[1].lower()
    saved_img_name = f"input_image.{orig_ext}"
    saved_img_path = pred_gen_dir / saved_img_name

    try:
        file.save(saved_img_path)
    except Exception as e:
        return _predict_error_response(f"Failed to save uploaded file securely: {e}", is_ajax)

    # 4. Model Inference & Explainability
    try:
        model = load_model(modality, model_id)
    except Exception as e:
        return _predict_error_response(f"Error loading model '{model_name}': {e}", is_ajax)

    try:
        dl_xai: Optional[Dict[str, str]] = None
        ml_xai: Optional[Dict[str, Any]] = None

        if model_type == "Deep Learning":
            pred_res = predict_deep_learning(model, saved_img_path, model_id)
            dl_xai = explain_deep_learning(
                model=model,
                model_id=model_id,
                image_path=saved_img_path,
                output_subdir=pred_gen_dir,
                target_class=pred_res["class_index"]
            )
        else:
            features_vec, _ = extract_image_features(saved_img_path)
            pred_res = predict_classical_ml(model, features_vec, model_id)
            if model_metadata.get("supports_shap", False):
                ml_xai = explain_classical_ml(
                    model=model,
                    model_id=model_id,
                    features_vec=features_vec,
                    output_subdir=pred_gen_dir,
                    pred_info=pred_res
                )

        # Standardize ANEMIC / NON-ANEMIC label without altering internal model mapping
        pred_res["display_class"] = "ANEMIC" if int(pred_res["class_index"]) == 1 else "NON-ANEMIC"
        uploaded_rel_path = f"generated/{prediction_id}/{saved_img_name}"

        latest_pred = {
            "prediction_id": prediction_id,
            "timestamp": timestamp_str,
            "modality": modality,
            "modality_display": modality_info["display_name"],
            "input_method": input_method,
            "model_id": model_id,
            "model_name": model_name,
            "model_type": model_type,
            "result": pred_res,
            "uploaded_image_rel": uploaded_rel_path,
            "dl_xai": dl_xai,
            "ml_xai": ml_xai,
            "cm_filename": f"cm_{modality}_{model_id}.png",
            "roc_filename": f"roc_curves_{modality}.png",
            "pr_subpath": f"phase5/precision_recall_curves/pr_curves_{modality}.png",
        }
        session["latest_prediction"] = latest_pred

        history_saved = False
        try:
            history_saved = save_prediction_record(
                prediction_id=prediction_id,
                created_at=timestamp_str,
                original_filename=file.filename or saved_img_name,
                image_storage_path=uploaded_rel_path,
                modality=modality,
                modality_display=modality_info["display_name"],
                input_method=input_method,
                model_id=model_id,
                model_name=model_name,
                model_type=model_type,
                pred_result=pred_res,
                dl_xai=dl_xai,
                ml_xai=ml_xai,
                db_path=app.config.get("HISTORY_DB_PATH"),
            )
        except Exception as hist_err:
            app.logger.error(f"Failed to persist prediction history record {prediction_id}: {hist_err}")

        if is_ajax:
            dl_xai_urls = (
                {k: url_for("static", filename=v) for k, v in dl_xai.items()}
                if dl_xai else None
            )
            ml_xai_payload = None
            if ml_xai:
                ml_xai_payload = {
                    "available": ml_xai.get("available", False),
                    "reason": ml_xai.get("reason"),
                    "waterfall_url": url_for("static", filename=ml_xai["waterfall_plot"]) if ml_xai.get("waterfall_plot") else None,
                    "top_positive": ml_xai.get("top_positive", []),
                    "top_negative": ml_xai.get("top_negative", []),
                }
            return jsonify({
                "ok": True,
                "prediction_id": prediction_id,
                "timestamp": timestamp_str,
                "history_saved": history_saved,
                "input_method": input_method,
                "result": pred_res,
                "model_name": model_name,
                "model_type": model_type,
                "modality": modality,
                "modality_display": modality_info["display_name"],
                "uploaded_image_url": url_for("static", filename=uploaded_rel_path),
                "dl_xai": dl_xai_urls,
                "ml_xai": ml_xai_payload,
            })

        return render_template(
            "prediction.html",
            modalities=Config.SUPPORTED_MODALITIES,
            latest_prediction=latest_pred,
            just_predicted=True,
        )

    except Exception as e:
        return _predict_error_response(f"An error occurred during prediction processing: {e}", is_ajax)


@app.route("/dashboard")
def dashboard():
    latest_pred = session.get("latest_prediction")
    if not latest_pred:
        return render_template("dashboard.html", latest_prediction=None, compatible_metrics=[], selected_model_metrics=None)

    analytics = get_analytics_data()
    mod_display = latest_pred["modality_display"]
    compatible_metrics = [r for r in analytics["test_metrics"] if r.get("modality") == mod_display]

    # Match the selected model's Phase 5 pre-evaluated metrics row cleanly
    selected_model_metrics = None
    sel_name = latest_pred["model_name"].lower()
    for r in compatible_metrics:
        rn = str(r.get("model_name", "")).lower()
        if rn == sel_name or rn in sel_name or (rn == "svm" and "support vector machine" in sel_name) or (rn == "knn" and "nearest neighbors" in sel_name):
            selected_model_metrics = r
            break

    return render_template(
        "dashboard.html",
        latest_prediction=latest_pred,
        compatible_metrics=compatible_metrics,
        selected_model_metrics=selected_model_metrics,
    )


@app.route("/model_comparison")
def model_comparison():
    latest_pred = session.get("latest_prediction")
    if not latest_pred:
        return render_template("model_comparison.html", latest_prediction=None, compatible_metrics=[])

    analytics = get_analytics_data()
    mod_display = latest_pred["modality_display"]
    compatible_metrics = [r for r in analytics["test_metrics"] if r.get("modality") == mod_display]

    return render_template(
        "model_comparison.html",
        latest_prediction=latest_pred,
        compatible_metrics=compatible_metrics,
    )


@app.route("/explainable_ai")
def explainable_ai():
    latest_pred = session.get("latest_prediction")
    return render_template("explainable_ai.html", latest_prediction=latest_pred)


@app.route("/prediction_history")
def prediction_history():
    db_error = None
    records = []
    try:
        records = list_predictions(db_path=app.config.get("HISTORY_DB_PATH"))
    except Exception as exc:
        app.logger.error(f"Error loading prediction history: {exc}")
        db_error = "Prediction history database is temporarily unavailable. Existing models and analysis tools remain operational."
    return render_template("prediction_history.html", records=records, db_error=db_error)


@app.route("/prediction_history/<prediction_id>")
def prediction_history_detail(prediction_id: str):
    try:
        record = get_prediction_by_id(prediction_id, db_path=app.config.get("HISTORY_DB_PATH"))
    except Exception as exc:
        app.logger.error(f"Error reading prediction history detail {prediction_id}: {exc}")
        flash("Unable to load the requested prediction record due to a database error.", "error")
        return redirect(url_for("prediction_history"))

    if record is None:
        abort(404)
    return render_template("prediction_history_detail.html", record=record)


@app.route("/prediction_history/<prediction_id>/delete", methods=["POST"])
def delete_prediction_history_item(prediction_id: str):
    is_ajax = request.headers.get("X-Requested-With") == "XMLHttpRequest"
    try:
        deleted, removed_files = delete_prediction_by_id(
            prediction_id, db_path=app.config.get("HISTORY_DB_PATH")
        )
    except Exception as exc:
        app.logger.error(f"Error deleting prediction {prediction_id}: {exc}")
        if is_ajax:
            return jsonify({"ok": False, "error": "Database error while deleting record."}), 500
        flash("Unable to delete prediction record due to a database error.", "error")
        return redirect(url_for("prediction_history"))

    if not deleted:
        if is_ajax:
            return jsonify({"ok": False, "error": "Prediction record not found."}), 404
        flash("Prediction record was not found or was already deleted.", "warning")
        return redirect(url_for("prediction_history"))

    latest = session.get("latest_prediction")
    if latest and latest.get("prediction_id") == prediction_id:
        session.pop("latest_prediction", None)

    if is_ajax:
        return jsonify({"ok": True, "prediction_id": prediction_id, "removed_files": removed_files})
    flash("Prediction record and its exclusive artifacts were permanently deleted.", "success")
    return redirect(url_for("prediction_history"))


@app.route("/prediction_history/delete_all", methods=["POST"])
def delete_all_prediction_history():
    is_ajax = request.headers.get("X-Requested-With") == "XMLHttpRequest"
    confirmed = (request.form.get("confirm_delete_all") or "").lower() == "true"
    if not confirmed and request.is_json:
        confirmed = bool((request.get_json(silent=True) or {}).get("confirm_delete_all"))

    if not confirmed:
        if is_ajax:
            return jsonify({"ok": False, "error": "Explicit confirmation is required before deleting all history."}), 400
        flash("Delete All requires explicit confirmation.", "warning")
        return redirect(url_for("prediction_history"))

    try:
        deleted_rows, removed_files = delete_all_predictions(
            db_path=app.config.get("HISTORY_DB_PATH")
        )
    except Exception as exc:
        app.logger.error(f"Error clearing prediction history: {exc}")
        if is_ajax:
            return jsonify({"ok": False, "error": "Database error while deleting all history."}), 500
        flash("Unable to clear prediction history due to a database error.", "error")
        return redirect(url_for("prediction_history"))

    session.pop("latest_prediction", None)

    if is_ajax:
        return jsonify({"ok": True, "deleted_count": deleted_rows, "removed_files": removed_files})
    flash(f"Cleared {deleted_rows} saved prediction record(s) from history.", "success")
    return redirect(url_for("prediction_history"))


@app.route("/artifact_image/<path:subpath>")
def artifact_image(subpath: str):
    """Safely serve strictly whitelisted visual PNG charts from results/."""
    normalized = subpath.replace("\\", "/").lstrip("/")
    if not any(normalized.startswith(prefix) for prefix in _ALLOWED_ARTIFACT_PREFIXES):
        abort(404)
    if not normalized.lower().endswith((".png", ".jpg", ".jpeg")):
        abort(404)
    target = (Config.RESULTS_DIR / normalized).resolve()
    results_root = Config.RESULTS_DIR.resolve()
    if results_root not in target.parents or not target.is_file():
        abort(404)
    return send_from_directory(str(target.parent), target.name)


# Error Handlers
@app.errorhandler(400)
def bad_request_error(e):
    return render_template("error.html", error_code=400, error_title="Bad Request", error_message="The request could not be understood or was missing required parameters."), 400


@app.errorhandler(404)
def not_found_error(e):
    return render_template("error.html", error_code=404, error_title="Page Not Found", error_message="The requested resource or page could not be located on the server."), 404


@app.errorhandler(413)
def request_entity_too_large(e):
    return render_template("error.html", error_code=413, error_title="Payload Too Large", error_message="Uploaded image exceeds the maximum allowed file size of 16 MB. Please upload a smaller image."), 413


@app.errorhandler(500)
def internal_server_error(e):
    return render_template("error.html", error_code=500, error_title="Internal Server Error", error_message="An unexpected error occurred while processing your request. Please try again or return home."), 500


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5001))
    print(f"\n==================================================================")
    print(f"ANEMIAScan AI WEB APPLICATION RUNNING")
    print(f"URL: http://127.0.0.1:{port}/")
    print(f"==================================================================\n")
    app.run(host="127.0.0.1", port=port, debug=False)
