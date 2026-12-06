"""
Persistent Prediction History Service (SQLite + Controlled Artifact Storage)
Stores immutable snapshots of completed predictions, model evaluation metrics,
and generated Explainable AI artifacts, with safe individual and bulk deletion.
"""

import json
import shutil
import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from werkzeug.utils import secure_filename

from config import BASE_DIR, Config
from src.dashboard_data import get_analytics_data


def _get_db_path(db_path: Optional[Path] = None) -> Path:
    path = Path(db_path) if db_path is not None else Path(Config.HISTORY_DB_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _connect(db_path: Optional[Path] = None) -> sqlite3.Connection:
    conn = sqlite3.connect(str(_get_db_path(db_path)), timeout=15.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def init_history_db(db_path: Optional[Path] = None) -> None:
    """Create the prediction history table and indexes if they do not exist."""
    with _connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                prediction_id TEXT UNIQUE NOT NULL,
                created_at TEXT NOT NULL,
                image_filename TEXT NOT NULL,
                image_storage_path TEXT NOT NULL,
                modality TEXT NOT NULL,
                modality_display TEXT NOT NULL,
                input_method TEXT NOT NULL,
                model_id TEXT NOT NULL,
                model_name TEXT NOT NULL,
                model_type TEXT NOT NULL,
                checkpoint_identifier TEXT NOT NULL,
                predicted_class TEXT NOT NULL,
                class_index INTEGER NOT NULL,
                confidence REAL,
                prediction_status TEXT NOT NULL DEFAULT 'COMPLETED',
                prediction_payload_json TEXT NOT NULL,
                evaluation_snapshot_json TEXT NOT NULL,
                explainability_snapshot_json TEXT NOT NULL,
                explanation_status TEXT NOT NULL
            );
            """
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_predictions_created_at ON predictions (created_at DESC, id DESC);"
        )
        conn.commit()


def get_checkpoint_identifier(modality: str, model_id: str) -> str:
    """Return a clean filename/epoch checkpoint identifier without exposing server paths."""
    if modality == "eye_conjunctiva" and model_id == "custom_cnn":
        return "best_custom_cnn_eye.pth (epoch 6)"
    if modality == "eye_conjunctiva" and model_id == "resnet18":
        return "best_resnet18_eye.pth (epoch 5)"
    return f"{model_id}_{modality}.joblib"


def build_evaluation_snapshot(
    modality: str,
    modality_display: str,
    model_id: str,
    model_name: str,
) -> Dict[str, Any]:
    """Capture an immutable snapshot of saved Phase 5 test evaluation metrics for this model & modality."""
    analytics = get_analytics_data()
    compatible_metrics = [r for r in analytics.get("test_metrics", []) if r.get("modality") == modality_display]

    matched_row: Optional[Dict[str, Any]] = None
    sel_name = model_name.lower()
    for row in compatible_metrics:
        rn = str(row.get("model_name", "")).lower()
        if (
            rn == sel_name
            or rn in sel_name
            or (rn == "svm" and "support vector machine" in sel_name)
            or (rn == "knn" and "nearest neighbors" in sel_name)
        ):
            matched_row = row
            break

    cm_rel = f"images/confusion_matrices/cm_{modality}_{model_id}.png"
    roc_rel = f"images/charts/roc_curves_{modality}.png"
    pr_subpath = f"phase5/precision_recall_curves/pr_curves_{modality}.png"

    static_root = BASE_DIR / "static"
    snapshot: Dict[str, Any] = {
        "model_name": model_name,
        "modality": modality_display,
        "evaluation_dataset": "Phase 5 Hold-Out Test Set",
        "report_reference": "results/phase5/reports/final_test_metrics.csv",
        "cm_rel_path": cm_rel if (static_root / cm_rel).is_file() else None,
        "roc_rel_path": roc_rel if (static_root / roc_rel).is_file() else None,
        "pr_subpath": pr_subpath if (Config.RESULTS_DIR / pr_subpath).is_file() else None,
    }

    if matched_row:
        snapshot["metrics"] = {
            "total_test_samples": int(matched_row.get("total_test_samples", 0)),
            "anemia_test_samples": int(matched_row.get("anemia_test_samples", 0)),
            "non_anemia_test_samples": int(matched_row.get("non_anemia_test_samples", 0)),
            "accuracy": round(float(matched_row["accuracy"]) * 100, 2) if matched_row.get("accuracy") is not None else None,
            "balanced_accuracy": round(float(matched_row["balanced_accuracy"]) * 100, 2) if matched_row.get("balanced_accuracy") is not None else None,
            "precision": round(float(matched_row["precision"]) * 100, 2) if matched_row.get("precision") is not None else None,
            "recall": round(float(matched_row["recall_sensitivity"]) * 100, 2) if matched_row.get("recall_sensitivity") is not None else None,
            "sensitivity": round(float(matched_row["recall_sensitivity"]) * 100, 2) if matched_row.get("recall_sensitivity") is not None else None,
            "specificity": round(float(matched_row["specificity"]) * 100, 2) if matched_row.get("specificity") is not None else None,
            "f1_score": round(float(matched_row["f1_score"]), 4) if matched_row.get("f1_score") is not None else None,
            "macro_f1": round(float(matched_row["macro_f1"]), 4) if matched_row.get("macro_f1") is not None else None,
            "roc_auc": round(float(matched_row["roc_auc"]), 4) if matched_row.get("roc_auc") is not None else None,
            "pr_auc": round(float(matched_row["pr_auc"]), 4) if matched_row.get("pr_auc") is not None else None,
            "true_positives": int(matched_row.get("true_positives", 0)),
            "false_positives": int(matched_row.get("false_positives", 0)),
            "true_negatives": int(matched_row.get("true_negatives", 0)),
            "false_negatives": int(matched_row.get("false_negatives", 0)),
        }
    else:
        snapshot["metrics"] = {}

    return snapshot


def build_explainability_snapshot(
    model_type: str,
    modality_display: str,
    model_name: str,
    dl_xai: Optional[Dict[str, str]],
    ml_xai: Optional[Dict[str, Any]],
) -> Tuple[Dict[str, Any], str]:
    """Build explainability snapshot and status ('GENERATED', 'UNAVAILABLE', or 'FAILED')."""
    if model_type == "Deep Learning":
        if dl_xai and any(dl_xai.values()):
            return {
                "method": "Grad-CAM, LayerCAM, Guided Backpropagation, Guided Grad-CAM",
                "dl_xai": dl_xai,
                "ml_xai": None,
                "reason": None,
            }, "GENERATED"
        return {
            "method": "Grad-CAM / LayerCAM",
            "dl_xai": None,
            "ml_xai": None,
            "reason": f"Saliency visualization was unavailable for {model_name} on {modality_display}.",
        }, "UNAVAILABLE"

    if ml_xai and ml_xai.get("available"):
        return {
            "method": "SHAP Feature Attributions",
            "dl_xai": None,
            "ml_xai": ml_xai,
            "reason": None,
        }, "GENERATED"

    if ml_xai and ml_xai.get("reason"):
        return {
            "method": "SHAP Feature Attributions",
            "dl_xai": None,
            "ml_xai": ml_xai,
            "reason": str(ml_xai["reason"]),
        }, "FAILED"

    return {
        "method": "SHAP Feature Attributions",
        "dl_xai": None,
        "ml_xai": None,
        "reason": f"SHAP background distributions are calibrated exclusively for Eye Conjunctiva Classical ML pipelines, not {modality_display}.",
    }, "UNAVAILABLE"


def _validate_generated_rel_path(rel_path: Optional[str]) -> Optional[Path]:
    """Validate that a stored static-relative path points strictly inside Config.GENERATED_FOLDER."""
    if not rel_path or not isinstance(rel_path, str):
        return None
    norm = rel_path.replace("\\", "/").lstrip("/")
    if not norm.startswith("generated/"):
        return None
    static_root = (BASE_DIR / "static").resolve()
    gen_root = Config.GENERATED_FOLDER.resolve()
    target = (static_root / norm).resolve()
    if gen_root not in target.parents:
        return None
    return target


def _check_rel_artifact_exists(rel_path: Optional[str]) -> bool:
    if not rel_path or not isinstance(rel_path, str):
        return False
    norm = rel_path.replace("\\", "/").lstrip("/")
    static_root = (BASE_DIR / "static").resolve()
    target = (static_root / norm).resolve()
    return static_root in target.parents and target.is_file()


def save_prediction_record(
    prediction_id: str,
    created_at: str,
    original_filename: str,
    image_storage_path: str,
    modality: str,
    modality_display: str,
    input_method: str,
    model_id: str,
    model_name: str,
    model_type: str,
    pred_result: Dict[str, Any],
    dl_xai: Optional[Dict[str, str]],
    ml_xai: Optional[Dict[str, Any]],
    db_path: Optional[Path] = None,
) -> bool:
    """Persist a completed prediction record and immutable evaluation/XAI snapshots into SQLite."""
    init_history_db(db_path)
    safe_name = secure_filename(original_filename or "uploaded_image.jpg") or "uploaded_image.jpg"
    valid_target = _validate_generated_rel_path(image_storage_path)
    if valid_target is None:
        raise ValueError("Invalid generated image storage path.")

    eval_snapshot = build_evaluation_snapshot(modality, modality_display, model_id, model_name)
    xai_snapshot, xai_status = build_explainability_snapshot(
        model_type, modality_display, model_name, dl_xai, ml_xai
    )
    checkpoint_id = get_checkpoint_identifier(modality, model_id)
    confidence_val = pred_result.get("confidence")

    payload_snapshot = {
        "predicted_class_raw": pred_result.get("predicted_class"),
        "display_class": pred_result.get("display_class"),
        "class_index": int(pred_result.get("class_index", 0)),
        "prob_anemia": pred_result.get("prob_anemia"),
        "prob_non_anemia": pred_result.get("prob_non_anemia"),
        "confidence": confidence_val,
        "probability_mismatch": bool(pred_result.get("probability_mismatch", False)),
        "decision_score": pred_result.get("decision_score"),
        "leaf_id": pred_result.get("leaf_id"),
        "confidence_note": pred_result.get("confidence_note"),
    }

    with _connect(db_path) as conn:
        conn.execute(
            """
            INSERT INTO predictions (
                prediction_id, created_at, image_filename, image_storage_path,
                modality, modality_display, input_method,
                model_id, model_name, model_type, checkpoint_identifier,
                predicted_class, class_index, confidence, prediction_status,
                prediction_payload_json, evaluation_snapshot_json, explainability_snapshot_json,
                explanation_status
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
            """,
            (
                prediction_id,
                created_at,
                safe_name,
                image_storage_path.replace("\\", "/"),
                modality,
                modality_display,
                input_method,
                model_id,
                model_name,
                model_type,
                checkpoint_id,
                str(pred_result["display_class"]),
                int(pred_result["class_index"]),
                float(confidence_val) if confidence_val is not None else None,
                "COMPLETED",
                json.dumps(payload_snapshot),
                json.dumps(eval_snapshot),
                json.dumps(xai_snapshot),
                xai_status,
            ),
        )
        conn.commit()
    return True


def _extract_owned_artifact_rels(record: Dict[str, Any]) -> List[str]:
    """Collect relative static/generated paths associated with a prediction record."""
    paths: List[str] = []
    if record.get("image_storage_path"):
        paths.append(record["image_storage_path"])
    xai = record.get("explainability_snapshot") or {}
    dl_xai = xai.get("dl_xai") or {}
    for val in dl_xai.values():
        if val:
            paths.append(val)
    ml_xai = xai.get("ml_xai") or {}
    if ml_xai.get("waterfall_plot"):
        paths.append(ml_xai["waterfall_plot"])
    return paths


def _hydrate_row(row: sqlite3.Row) -> Dict[str, Any]:
    pred_payload = json.loads(row["prediction_payload_json"])
    eval_snapshot = json.loads(row["evaluation_snapshot_json"])
    xai_snapshot = json.loads(row["explainability_snapshot_json"])

    img_rel = row["image_storage_path"]
    dl_xai = xai_snapshot.get("dl_xai")
    dl_xai_exists: Dict[str, bool] = {}
    if isinstance(dl_xai, dict):
        dl_xai_exists = {k: _check_rel_artifact_exists(v) for k, v in dl_xai.items()}

    ml_xai = xai_snapshot.get("ml_xai")
    ml_waterfall_exists = bool(
        isinstance(ml_xai, dict) and _check_rel_artifact_exists(ml_xai.get("waterfall_plot"))
    )

    return {
        "id": int(row["id"]),
        "prediction_id": row["prediction_id"],
        "created_at": row["created_at"],
        "image_filename": row["image_filename"],
        "image_storage_path": img_rel,
        "image_exists": _check_rel_artifact_exists(img_rel),
        "modality": row["modality"],
        "modality_display": row["modality_display"],
        "input_method": row["input_method"],
        "model_id": row["model_id"],
        "model_name": row["model_name"],
        "model_type": row["model_type"],
        "checkpoint_identifier": row["checkpoint_identifier"],
        "predicted_class": row["predicted_class"],
        "class_index": int(row["class_index"]),
        "confidence": row["confidence"],
        "prediction_status": row["prediction_status"],
        "prediction_payload": pred_payload,
        "evaluation_snapshot": eval_snapshot,
        "explainability_snapshot": xai_snapshot,
        "explanation_status": row["explanation_status"],
        "dl_xai_exists": dl_xai_exists,
        "ml_waterfall_exists": ml_waterfall_exists,
    }


def list_predictions(db_path: Optional[Path] = None) -> List[Dict[str, Any]]:
    """Return all saved predictions ordered newest-first."""
    init_history_db(db_path)
    with _connect(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM predictions ORDER BY created_at DESC, id DESC;"
        ).fetchall()
    return [_hydrate_row(r) for r in rows]


def get_prediction_by_id(prediction_id: str, db_path: Optional[Path] = None) -> Optional[Dict[str, Any]]:
    """Fetch a single prediction record by its unique prediction_id."""
    if not prediction_id or not prediction_id.replace("-", "").replace("_", "").isalnum():
        return None
    init_history_db(db_path)
    with _connect(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM predictions WHERE prediction_id = ?;",
            (prediction_id,),
        ).fetchone()
    return _hydrate_row(row) if row is not None else None


def _is_artifact_referenced_elsewhere(
    conn: sqlite3.Connection,
    rel_path: str,
    excluding_prediction_ids: set,
) -> bool:
    """Ensure a file in generated/ is not deleted if any surviving record still references it."""
    norm_target = rel_path.replace("\\", "/")
    rows = conn.execute(
        "SELECT prediction_id, image_storage_path, explainability_snapshot_json FROM predictions;"
    ).fetchall()
    for row in rows:
        if row["prediction_id"] in excluding_prediction_ids:
            continue
        if (row["image_storage_path"] or "").replace("\\", "/") == norm_target:
            return True
        xai = json.loads(row["explainability_snapshot_json"] or "{}")
        dl = xai.get("dl_xai") or {}
        for v in dl.values():
            if v and v.replace("\\", "/") == norm_target:
                return True
        ml = xai.get("ml_xai") or {}
        if ml.get("waterfall_plot") and ml["waterfall_plot"].replace("\\", "/") == norm_target:
            return True
    return False


def _safe_delete_artifacts(
    artifact_rels: List[str],
    conn: sqlite3.Connection,
    excluding_prediction_ids: set,
) -> int:
    """Safely remove exclusively owned files strictly inside Config.GENERATED_FOLDER."""
    removed = 0
    candidate_dirs = set()
    gen_root = Config.GENERATED_FOLDER.resolve()

    for rel in artifact_rels:
        if _is_artifact_referenced_elsewhere(conn, rel, excluding_prediction_ids):
            continue
        target = _validate_generated_rel_path(rel)
        if target is None:
            continue
        if target.is_file():
            try:
                target.unlink()
                removed += 1
            except OSError:
                pass
        if target.parent != gen_root and gen_root in target.parent.parents:
            candidate_dirs.add(target.parent)

    for d in candidate_dirs:
        if d.is_dir():
            try:
                if not any(d.iterdir()):
                    d.rmdir()
            except OSError:
                pass
    return removed


def delete_prediction_by_id(
    prediction_id: str,
    db_path: Optional[Path] = None,
) -> Tuple[bool, int]:
    """Delete one prediction record and its unreferenced generated artifacts."""
    record = get_prediction_by_id(prediction_id, db_path=db_path)
    if record is None:
        return False, 0

    artifact_rels = _extract_owned_artifact_rels(record)
    init_history_db(db_path)
    with _connect(db_path) as conn:
        removed = _safe_delete_artifacts(artifact_rels, conn, {prediction_id})
        cur = conn.execute("DELETE FROM predictions WHERE prediction_id = ?;", (prediction_id,))
        conn.commit()
        deleted = cur.rowcount > 0

    # Also clean prediction folder inside generated/ only if no other record points inside it
    pred_dir = (Config.GENERATED_FOLDER / prediction_id).resolve()
    gen_root = Config.GENERATED_FOLDER.resolve()
    if deleted and gen_root in pred_dir.parents and pred_dir.is_dir():
        try:
            if not any(pred_dir.iterdir()):
                pred_dir.rmdir()
        except OSError:
            pass

    return deleted, removed


def delete_all_predictions(db_path: Optional[Path] = None) -> Tuple[int, int]:
    """Delete every prediction record and all exclusively generated artifacts under static/generated/."""
    init_history_db(db_path)
    records = list_predictions(db_path=db_path)
    if not records:
        return 0, 0

    all_ids = {r["prediction_id"] for r in records}
    all_rels: List[str] = []
    for r in records:
        all_rels.extend(_extract_owned_artifact_rels(r))

    with _connect(db_path) as conn:
        removed_files = _safe_delete_artifacts(all_rels, conn, all_ids)
        cur = conn.execute("DELETE FROM predictions;")
        conn.commit()
        deleted_rows = cur.rowcount

    # Clean empty per-prediction directories inside Config.GENERATED_FOLDER only
    gen_root = Config.GENERATED_FOLDER.resolve()
    for pid in all_ids:
        pred_dir = (gen_root / pid).resolve()
        if gen_root in pred_dir.parents and pred_dir.is_dir():
            try:
                if not any(pred_dir.iterdir()):
                    shutil.rmtree(pred_dir, ignore_errors=True)
            except OSError:
                pass

    return deleted_rows, removed_files
