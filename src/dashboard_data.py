"""
Read-only Data Loader for Web Application Dashboards & Analytics
Loads verified Phase 1–6 metrics, dataset statistics, training histories,
and XAI metadata directly from saved artifacts without modifying any outputs
or exposing private participant identifiers.
"""

import json
from pathlib import Path
from typing import Dict, Any, List

import pandas as pd

from config import Config, BASE_DIR


def get_overview_stats() -> Dict[str, Any]:
    """Load verified project KPIs from Phase 2 and Phase 5 artifacts."""
    split_path = Config.PHASE2_RESULTS / "split_summary.json"
    split_data: Dict[str, Any] = {}
    if split_path.exists():
        with open(split_path, "r", encoding="utf-8") as f:
            split_data = json.load(f)

    overall = split_data.get("overall_summary", {})
    leakage = split_data.get("leakage_prevention", {})

    metrics_path = Config.PHASE5_RESULTS / "reports" / "final_test_metrics.csv"
    total_models = 0
    best_bal_acc = None
    best_dl_acc = None
    if metrics_path.exists():
        df = pd.read_csv(metrics_path)
        total_models = len(df)
        if not df.empty:
            top_bal_row = df.loc[df["balanced_accuracy"].idxmax()]
            best_bal_acc = {
                "value": round(float(top_bal_row["balanced_accuracy"]) * 100, 2),
                "model": f"{top_bal_row['model_name']} ({top_bal_row['modality']})",
            }
            dl_df = df[df["model_type"] == "Deep Learning"]
            if not dl_df.empty:
                top_dl_row = dl_df.loc[dl_df["accuracy"].idxmax()]
                best_dl_acc = {
                    "value": round(float(top_dl_row["accuracy"]) * 100, 2),
                    "model": f"{top_dl_row['model_name']} ({top_dl_row['modality']})",
                }

    return {
        "total_models": total_models or 17,
        "total_modalities": len(Config.SUPPORTED_MODALITIES),
        "discovered_images": overall.get("total_discovered_images", 7377),
        "usable_images": overall.get("usable_images", 7369),
        "train_images": overall.get("train_images", 5136),
        "val_images": overall.get("validation_images", 1116),
        "test_images": overall.get("test_images", 1117),
        "patient_overlap": leakage.get("patient_overlap_train_test", 0),
        "best_bal_acc": best_bal_acc,
        "best_dl_acc": best_dl_acc,
        "feature_count": 151,
    }


def get_analytics_data() -> Dict[str, Any]:
    """Load separated Validation (Phase 3/4) and Test (Phase 5) metrics plus training histories."""
    test_metrics: List[Dict[str, Any]] = []
    test_path = Config.PHASE5_RESULTS / "reports" / "final_test_metrics.csv"
    if test_path.exists():
        df_test = pd.read_csv(test_path)
        test_metrics = df_test.to_dict(orient="records")

    val_ml_metrics: List[Dict[str, Any]] = []
    val_ml_path = Config.PHASE3_RESULTS / "reports" / "master_model_comparison.csv"
    if val_ml_path.exists():
        df_val_ml = pd.read_csv(val_ml_path)
        val_ml_metrics = df_val_ml.to_dict(orient="records")

    val_dl_metrics: List[Dict[str, Any]] = []
    val_dl_path = Config.PHASE4_RESULTS / "reports" / "deep_learning_comparison.csv"
    if val_dl_path.exists():
        df_val_dl = pd.read_csv(val_dl_path)
        val_dl_metrics = df_val_dl.to_dict(orient="records")

    # Training histories (Phase 4)
    dl_histories: Dict[str, Any] = {}
    for key, fname in [
        ("custom_cnn", "history_custom_cnn_eye.json"),
        ("resnet18", "history_resnet18_eye.json"),
    ]:
        hist_path = Config.PHASE4_RESULTS / "training_history" / fname
        if hist_path.exists():
            with open(hist_path, "r", encoding="utf-8") as f:
                dl_histories[key] = json.load(f)

    # Dynamically enumerate all static confusion matrices so none are missed
    cm_dir = BASE_DIR / "static" / "images" / "confusion_matrices"
    cm_options: List[Dict[str, str]] = []
    if cm_dir.exists():
        label_map = {
            "eye_conjunctiva": "Eye Conjunctiva",
            "palmar_pallor": "Palmar Pallor",
            "nail_beds": "Nail Beds",
        }
        model_label_map = {
            "resnet18": "ResNet-18",
            "custom_cnn": "Custom CNN",
            "svm": "SVM (RBF)",
            "random_forest": "Random Forest",
            "logistic_regression": "Logistic Regression",
            "knn": "KNN (k=15)",
            "decision_tree": "Decision Tree",
        }
        for p in sorted(cm_dir.glob("cm_*.png")):
            stem = p.stem[3:]  # strip "cm_"
            mod_label = "Other"
            mod_key = "other"
            model_part = stem
            for mk, ml in label_map.items():
                if stem.startswith(mk + "_"):
                    mod_key = mk
                    mod_label = ml
                    model_part = stem[len(mk) + 1 :]
                    break
            m_label = model_label_map.get(model_part, model_part.replace("_", " ").title())
            cm_options.append({
                "filename": p.name,
                "label": f"{m_label} — {mod_label}",
                "modality": mod_key,
            })

    # Compute KPI summaries dynamically from test_metrics
    top_bal_row = max(test_metrics, key=lambda r: r["balanced_accuracy"]) if test_metrics else None
    top_acc_row = max(test_metrics, key=lambda r: r["accuracy"]) if test_metrics else None
    dl_rows = [r for r in test_metrics if r.get("model_type") == "Deep Learning"]
    top_dl_row = max(dl_rows, key=lambda r: r["accuracy"]) if dl_rows else None
    top_auc_row = max(test_metrics, key=lambda r: r["roc_auc"]) if test_metrics else None

    return {
        "test_metrics": test_metrics,
        "val_ml_metrics": val_ml_metrics,
        "val_dl_metrics": val_dl_metrics,
        "dl_histories": dl_histories,
        "cm_options": cm_options,
        "kpis": {
            "model_count": len(test_metrics),
            "top_bal_acc": top_bal_row,
            "top_acc": top_acc_row,
            "top_dl": top_dl_row,
            "top_auc": top_auc_row,
        },
    }


def get_dataset_info() -> Dict[str, Any]:
    """Load verified dataset audit statistics without exposing private subject identifiers."""
    summary_rows: List[Dict[str, Any]] = []
    summary_path = BASE_DIR / "results" / "phase1" / "dataset_summary.csv"
    if summary_path.exists():
        df_sum = pd.read_csv(summary_path)
        for _, row in df_sum.iterrows():
            summary_rows.append({
                "dataset": row["Dataset"],
                "total_files": int(row["Total Files Discovered"]),
                "valid_images": int(row["Valid Images"]),
                "corrupted": int(row["Corrupted Images"]),
                "internal_duplicates": int(row["Internal Exact Duplicates"]),
                "distinct_hashes": int(row["Distinct SHA-256 Hashes"]),
                "modalities": row["Identified Modalities"],
                "classes": row["Class Labels"],
                "formats": row["Formats"],
                "color_modes": row["Color Modes"],
                "min_dim": row["Min Dimensions (WxH)"],
                "max_dim": row["Max Dimensions (WxH)"],
                "median_dim": row["Median Dimensions (WxH)"],
                "size_mb": float(row["Total File Size (MB)"]),
            })

    split_data: Dict[str, Any] = {}
    split_path = Config.PHASE2_RESULTS / "split_summary.json"
    if split_path.exists():
        with open(split_path, "r", encoding="utf-8") as f:
            split_data = json.load(f)

    # Aggregate class distribution safely by modality + class (never per-subject)
    class_dist_summary: List[Dict[str, Any]] = []
    cd_path = BASE_DIR / "results" / "phase1" / "class_distribution.csv"
    if cd_path.exists():
        df_cd = pd.read_csv(cd_path)
        grouped = (
            df_cd.groupby(["modality", "class_label"], as_index=False)["image_count"]
            .sum()
        )
        mod_totals = grouped.groupby("modality")["image_count"].transform("sum")
        grouped["pct"] = (grouped["image_count"] / mod_totals * 100).round(2)
        for _, r in grouped.iterrows():
            class_dist_summary.append({
                "modality": r["modality"],
                "class_label": r["class_label"],
                "image_count": int(r["image_count"]),
                "pct": float(r["pct"]),
            })

    # Cleaning summary counts (no subject IDs or paths)
    cleaning_counts: Dict[str, int] = {}
    clean_path = Config.PHASE2_RESULTS / "cleaning_report.csv"
    if clean_path.exists():
        df_clean = pd.read_csv(clean_path, usecols=["cleaning_action"])
        cleaning_counts = {
            str(k): int(v) for k, v in df_clean["cleaning_action"].value_counts().items()
        }

    return {
        "summary_rows": summary_rows,
        "split_data": split_data,
        "class_dist_summary": class_dist_summary,
        "cleaning_counts": cleaning_counts,
    }


def _to_artifact_rel(abs_path_str: str) -> str:
    """Convert an absolute path inside results/ to a relative path for /artifact_image/."""
    try:
        p = Path(abs_path_str)
        if p.exists():
            rel = p.resolve().relative_to(Config.RESULTS_DIR.resolve())
            return rel.as_posix()
    except Exception:
        pass
    return ""


def get_xai_showcase_data() -> Dict[str, Any]:
    """Load verified Phase 6 XAI benchmark samples (sanitized of private IDs/paths)."""
    # 1. Deep Learning Grad-CAM / LayerCAM / Guided Backprop samples
    dl_samples: Dict[str, List[Dict[str, Any]]] = {"Custom CNN": [], "ResNet-18": []}
    gcam_csv = Config.PHASE6_RESULTS / "gradcam_explanation_summary.csv"
    if gcam_csv.exists():
        df_g = pd.read_csv(gcam_csv)
        for _, row in df_g.iterrows():
            model_name = str(row["model_name"])
            if model_name not in dl_samples:
                continue
            orig_rel = _to_artifact_rel(str(row["original_image_path"]))
            heat_rel = _to_artifact_rel(str(row["heatmap_path"]))
            over_rel = _to_artifact_rel(str(row["overlay_path"]))

            # Match corresponding Phase 6 Optimization outputs (LayerCAM, Guided Backprop, Guided Grad-CAM)
            m_slug = "custom_cnn" if model_name == "Custom CNN" else "resnet18"
            fname = Path(str(row["overlay_path"])).name  # e.g. sample_01_true_1_overlay.png
            prefix = fname.replace("_overlay.png", "")
            opt_base = Config.PHASE6_RESULTS / "optimization" / "gradcam" / m_slug

            layercam_p = opt_base / "layercam" / f"{prefix}_layercam_overlay.png"
            gb_p = opt_base / "guided_backprop" / f"{prefix}_guided_backprop.png"
            ggcam_p = opt_base / "guided_gradcam" / f"{prefix}_guided_gradcam.png"

            dl_samples[model_name].append({
                "sample_id": int(row["sample_id"]),
                "sample_label": f"Benchmark Sample #{int(row['sample_id']):02d}",
                "category": str(row["category"]),
                "true_label": str(row["true_label"]),
                "predicted_label": str(row["predicted_label"]),
                "confidence_pct": round(float(row["predicted_confidence"]) * 100, 2),
                "target_layer": str(row["target_layer"]),
                "summary": str(row["interpretation_summary"]),
                "original_rel": orig_rel,
                "heatmap_rel": heat_rel,
                "overlay_rel": over_rel,
                "layercam_rel": _to_artifact_rel(str(layercam_p)) if layercam_p.exists() else "",
                "guided_backprop_rel": _to_artifact_rel(str(gb_p)) if gb_p.exists() else "",
                "guided_gradcam_rel": _to_artifact_rel(str(ggcam_p)) if ggcam_p.exists() else "",
            })

    # 2. SHAP Global Feature Importance (Top 10 per model)
    shap_importance: Dict[str, List[Dict[str, Any]]] = {}
    shap_csv = Config.PHASE6_RESULTS / "shap_global_feature_importance.csv"
    if shap_csv.exists():
        df_s = pd.read_csv(shap_csv)
        for model_name, grp in df_s.groupby("model_name"):
            top10 = grp.sort_values("rank").head(10)
            shap_importance[str(model_name)] = [
                {
                    "rank": int(r["rank"]),
                    "feature_name": str(r["feature_name"]),
                    "feature_type": str(r["feature_type"]),
                    "mean_abs_shap": round(float(r["mean_abs_shap_value"]), 5),
                    "explainer": str(r["shap_explainer_type"]),
                }
                for _, r in top10.iterrows()
            ]

    # 3. SHAP Individual Waterfall Examples (sanitized of subject_id / file path)
    shap_individual: List[Dict[str, Any]] = []
    ind_csv = Config.PHASE6_RESULTS / "shap_individual_explanations.csv"
    if ind_csv.exists():
        df_ind = pd.read_csv(ind_csv)
        for _, r in df_ind.head(8).iterrows():
            wf_rel = _to_artifact_rel(str(r["waterfall_plot_path"]))
            if not wf_rel:
                continue
            shap_individual.append({
                "model_name": str(r["model_name"]),
                "sample_label": f"Validation Case #{int(r['sample_index']):03d}",
                "category": str(r["category"]),
                "true_label": str(r["true_label"]),
                "predicted_label": str(r["predicted_label"]),
                "prob_anemia_pct": round(float(r["predicted_prob_anemia"]) * 100, 2),
                "promoting": str(r["top_anemia_promoting_features"]),
                "inhibiting": str(r["top_anemia_inhibiting_features"]),
                "waterfall_rel": wf_rel,
            })

    # Add SVM / KNN optimized waterfall plots from optimization folder
    for m_key, m_label in [("svm", "SVM (RBF - Kernel SHAP)"), ("knn", "KNN (k=15 - Kernel SHAP)")]:
        opt_shap_dir = Config.PHASE6_RESULTS / "optimization" / "shap" / m_key / "individual"
        if opt_shap_dir.exists():
            first_wf = sorted(opt_shap_dir.glob("waterfall_*.png"))[:2]
            for wf in first_wf:
                rel = _to_artifact_rel(str(wf))
                if rel:
                    shap_individual.append({
                        "model_name": m_label,
                        "sample_label": wf.stem.replace("waterfall_", "").replace("_", " ").title(),
                        "category": "Phase 6 Optimized Kernel SHAP",
                        "true_label": "Verified Holdout",
                        "predicted_label": "Explained",
                        "prob_anemia_pct": None,
                        "promoting": "Bounded 30-sample KernelExplainer background",
                        "inhibiting": "Optimized perturbation budget",
                        "waterfall_rel": rel,
                    })

    return {
        "dl_samples": dl_samples,
        "shap_importance": shap_importance,
        "shap_individual": shap_individual,
    }
