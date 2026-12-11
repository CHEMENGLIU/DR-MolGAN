"""Train, evaluate and apply descriptor-based random forests for Qa and Qc.

This script generates publication-style outputs for:
1. model training and repeated nested CV performance,
2. observed-vs-predicted plots,
3. fold-wise performance summaries,
4. candidate amine prediction scatter plots with excellent-region highlighting,
5. plot-ready CSV tables for downstream analysis.

Usage examples:
    python property_models/capacity/train_rf.py --mode train
    python property_models/capacity/train_rf.py --mode predict --candidate-file candidates.csv
"""
from __future__ import annotations

# Allow direct execution from any working directory.
from pathlib import Path as _Path
import sys as _sys
_sys.dont_write_bytecode = True
_repository = next(p for p in _Path(__file__).resolve().parents if (p / 'runtime.py').is_file())
_sys.path.insert(0, str(_repository))
from runtime import ROOT as REPO, output_path


import argparse
import json
import sys
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_selection import VarianceThreshold
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, RandomizedSearchCV, RepeatedKFold
from sklearn.pipeline import Pipeline

HERE = Path(__file__).resolve().parent
MODEL_ROOT = HERE.parent
sys.path.insert(0, str(MODEL_ROOT))

from descriptor_config import *
from ml_utils import CorrelationFilter
from calculate_descriptors import DESCRIPTOR_COLUMNS, calculate_descriptors

DATA = HERE / "outputs/descriptors/cycle_capacity_with_pka.csv"
OUTPUT = HERE / "outputs/training"
TRAINING_DESCRIPTOR_TABLE = OUTPUT / "training_descriptors.csv"
CANDIDATES = [
    HERE.parent / "classification/classified_outputs/class_1_mono_primary_secondary_amine.csv",
    HERE.parent / "classification/classified_outputs/class_2_mono_tertiary_amine.csv",
]
NN_DISTANCE_COLUMNS = {"min_NN_distance", "mean_NN_distance", "max_NN_distance"}
MODEL_FEATURES = [c for c in DESCRIPTOR_COLUMNS if c not in NN_DISTANCE_COLUMNS]
MODEL_FEATURES.append("amine_pKa_mean")


def setup_output_dir():
    OUTPUT.mkdir(exist_ok=True, parents=True)


def descriptor_matrix(smiles, pka_values):
    from rdkit import Chem
    rows = []
    for row, value in enumerate(smiles):
        mol = Chem.MolFromSmiles(str(value))
        if mol is None:
            raise ValueError(f"Invalid SMILES at row {row}: {value!r}")
        rows.append(calculate_descriptors(str(value)))
    frame = pd.DataFrame(rows, columns=DESCRIPTOR_COLUMNS)
    frame = frame.drop(columns=[c for c in NN_DISTANCE_COLUMNS if c in frame.columns])
    frame["amine_pKa_mean"] = pd.to_numeric(pd.Series(pka_values).reset_index(drop=True), errors="coerce")
    if frame["amine_pKa_mean"].isna().any():
        raise ValueError("amine_pKa_mean contains missing or non-numeric values")
    frame = frame[MODEL_FEATURES]
    return frame.to_numpy(float), frame


def scores(observed, predicted):
    return {
        "R2": r2_score(observed, predicted),
        "RMSE": mean_squared_error(observed, predicted) ** 0.5,
        "MAE": mean_absolute_error(observed, predicted),
        "Spearman": spearmanr(observed, predicted).statistic,
    }


def estimator():
    return Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("variance", VarianceThreshold()),
        ("correlation", CorrelationFilter(CORRELATION_THRESHOLD)),
        ("model", RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=N_JOBS)),
    ])


def tune(X, y, cv, seed, target):
    parameters = QA_RF_PARAMETERS if target == "Qa" else QC_RF_PARAMETERS
    return RandomizedSearchCV(
        estimator(), parameters,
        n_iter=min(SEARCH_ITERATIONS, int(np.prod([len(v) for v in parameters.values()]))),
        scoring="neg_root_mean_squared_error",
        cv=cv,
        refit=True,
        random_state=seed,
        n_jobs=N_JOBS,
        error_score="raise",
    ).fit(X, y)


def compute_fold_split_indices(df):
    outer = RepeatedKFold(n_splits=OUTER_SPLITS, n_repeats=OUTER_REPEATS, random_state=RANDOM_STATE)
    idx = []
    for fold, (train_idx, test_idx) in enumerate(outer.split(df), 1):
        idx.append({"fold": fold, "train_idx": train_idx.tolist(), "test_idx": test_idx.tolist()})
    return idx


def train_target(X, y, target, export_dir):
    outer = RepeatedKFold(n_splits=OUTER_SPLITS, n_repeats=OUTER_REPEATS, random_state=RANDOM_STATE)
    fold_results = []
    all_predictions = []
    per_fold_data = []

    for fold, (train, test) in enumerate(outer.split(X), 1):
        inner = KFold(n_splits=INNER_SPLITS, shuffle=True, random_state=RANDOM_STATE + fold)
        fitted = tune(X[train], y[train], inner, RANDOM_STATE + fold, target)

        train_pred = fitted.predict(X[train])
        test_pred = fitted.predict(X[test])

        train_rows = [{
            "target": target,
            "fold": fold,
            "split": "train",
            "row_index": int(i),
            "observed": float(y[i]),
            "predicted": float(p),
        } for i, p in zip(train, train_pred)]

        test_rows = [{
            "target": target,
            "fold": fold,
            "split": "test",
            "row_index": int(i),
            "observed": float(y[i]),
            "predicted": float(p),
        } for i, p in zip(test, test_pred)]

        per_fold_data.extend(train_rows)
        per_fold_data.extend(test_rows)

        result = scores(y[test], test_pred)
        result.update({
            "target": target,
            "fold": fold,
            "best_parameters": json.dumps(fitted.best_params_),
        })
        fold_results.append(result)

        all_predictions.extend([
            {"target": target, "fold": fold, "row_index": int(i), "observed": float(y[i]), "predicted": float(p)}
            for i, p in zip(test, test_pred)
        ])

    folds = pd.DataFrame(fold_results)
    preds = pd.DataFrame(all_predictions)
    fold_frame = pd.DataFrame(per_fold_data)
    fold_frame.to_csv(export_dir / f"fold_observed_predicted_{target}.csv", index=False, encoding="utf-8-sig")

    final_cv = KFold(n_splits=INNER_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    final_search = tune(X, y, final_cv, RANDOM_STATE, target)
    joblib.dump(final_search.best_estimator_, export_dir / f"RF_Descriptors_{target}.joblib")
    with open(export_dir / f"RF_Descriptors_{target}_parameters.json", "w", encoding="utf-8") as f:
        json.dump(final_search.best_params_, f, ensure_ascii=False, indent=2)

    return folds, preds, final_search.best_estimator_


def style_figure(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(axis="both", labelsize=10)


def export_training_plots(folds, preds, target, export_dir):
    sns.set_theme(style="whitegrid", context="talk")
    averaged = preds.groupby("row_index", as_index=False).agg(
        observed=("observed", "first"), predicted=("predicted", "mean")
    )

    fig, axes = plt.subplots(1, 2, figsize=(12, 5.1))
    sns.boxplot(y=folds["R2"], ax=axes[0], color="#4C9F70", width=0.45)
    sns.stripplot(y=folds["R2"], ax=axes[0], color="#203040", size=5, alpha=0.7)
    axes[0].axhline(0, color="black", linewidth=0.8)
    axes[0].set_title(f"{target} repeated nested CV", fontsize=14)
    axes[0].set_ylabel("R²", fontsize=11)
    axes[0].set_xlabel("")
    axes[0].text(
        0.02, 0.04,
        f"Median R² = {folds['R2'].median():.3f}\nMedian RMSE = {folds['RMSE'].median():.3f}\nMedian MAE = {folds['MAE'].median():.3f}",
        transform=axes[0].transAxes,
        va="bottom",
        fontsize=9,
        bbox={"boxstyle": "round", "facecolor": "white", "alpha": 0.75},
    )
    style_figure(axes[0])

    sns.scatterplot(data=averaged, x="observed", y="predicted", ax=axes[1], color="#2676B8", s=40, alpha=0.8)
    lo = min(averaged["observed"].min(), averaged["predicted"].min())
    hi = max(averaged["observed"].max(), averaged["predicted"].max())
    axes[1].plot([lo, hi], [lo, hi], "k--", linewidth=1.2)
    axes[1].set_title(f"{target} observed vs predicted", fontsize=14)
    axes[1].set_xlabel("Observed", fontsize=11)
    axes[1].set_ylabel("Predicted", fontsize=11)
    style_figure(axes[1])
    fig.suptitle(f"Molecular descriptor random forest model: {target}", fontsize=16)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(export_dir / f"{target}_training_performance.png", dpi=400, bbox_inches="tight")
    fig.savefig(export_dir / f"{target}_training_performance.pdf", bbox_inches="tight")
    plt.close(fig)

    residuals = averaged.copy()
    residuals["residual"] = residuals["observed"] - residuals["predicted"]
    fig, ax = plt.subplots(figsize=(6.2, 4.8))
    sns.scatterplot(data=residuals, x="observed", y="residual", ax=ax, color="#D95F02", s=35, alpha=0.8)
    ax.axhline(0, color="black", linewidth=1.0, linestyle="--")
    ax.set_title(f"{target} residuals", fontsize=14)
    ax.set_xlabel("Observed", fontsize=11)
    ax.set_ylabel("Residual", fontsize=11)
    style_figure(ax)
    fig.tight_layout()
    fig.savefig(export_dir / f"{target}_residuals.png", dpi=400, bbox_inches="tight")
    fig.savefig(export_dir / f"{target}_residuals.pdf", bbox_inches="tight")
    plt.close(fig)


def build_excellent_region(train_df, target, q_low=0.25, q_high=0.75):
    q1 = train_df[target].quantile(q_low)
    q3 = train_df[target].quantile(q_high)
    median = train_df[target].median()
    sigma = train_df[target].std(ddof=1)
    return {
        "q1": q1,
        "q3": q3,
        "median": median,
        "sigma": sigma,
        "excellent_lower": max(q3, median + sigma),
        "excellent_upper": train_df[target].max(),
    }


def predict_new_amine_models(models, candidate_frame):
    candidate = candidate_frame.copy()
    for target in ["Qa", "Qc"]:
        candidate[f"predicted_{target}"] = models[target].predict(candidate[[c for c in candidate.columns if c.startswith("feat_") or c == "amine_pKa_mean"]].to_numpy(float))
    return candidate


def prepare_candidate_descriptors(csv_paths):
    frames = []
    for path in csv_paths:
        df = pd.read_csv(path)
        if "SMILES" not in df.columns and "smiles" in df.columns:
            df = df.rename(columns={"smiles": "SMILES"})
        if "SMILES" not in df.columns:
            raise ValueError(f"Candidate file {path} does not contain a SMILES column")
        if "amine_pKa_mean" not in df.columns:
            raise ValueError(f"Candidate file {path} requires amine_pKa_mean from ordinary amine-N site predictions")
        df["amine_pKa_mean"] = pd.to_numeric(df["amine_pKa_mean"], errors="coerce")
        if not np.isfinite(df["amine_pKa_mean"].to_numpy(float)).all():
            raise ValueError(f"Candidate file {path} contains missing or nonfinite amine_pKa_mean values")
        frames.append(df)
    candidate = pd.concat(frames, ignore_index=True)
    candidate = candidate.copy()

    missing = [col for col in MODEL_FEATURES if col not in candidate.columns]
    if missing:
        if "SMILES" not in candidate.columns:
            raise ValueError("Candidate file does not expose a SMILES field after parsing")
        smiles = candidate["SMILES"].astype(str)
        pka_values = candidate["amine_pKa_mean"]
        _, desc = descriptor_matrix(smiles, pka_values)
        desc = desc[MODEL_FEATURES]
        for col in MODEL_FEATURES:
            if col in candidate.columns:
                candidate[col] = pd.to_numeric(candidate[col], errors="coerce")
        for col in MODEL_FEATURES:
            if col not in candidate.columns:
                candidate[col] = desc[col].to_numpy()

    feature_df = candidate[MODEL_FEATURES].copy()
    for c in MODEL_FEATURES:
        feature_df[c] = pd.to_numeric(feature_df[c], errors="coerce")
    return candidate, feature_df


def export_candidate_scatter(model_predictions, export_dir):
    sns.set_theme(style="whitegrid", context="talk")
    scores_df = model_predictions.copy()
    for target in ["Qa", "Qc"]:
        region = build_excellent_region(scores_df[["Qa", "Qc"]], target)
        scores_df[f"excellent_{target}"] = scores_df[target] >= region["excellent_lower"]

    fig, ax = plt.subplots(figsize=(7.8, 6.2))
    ax.scatter(
        scores_df["Qa"], scores_df["Qc"], s=50, c=["#2E7D63" if row["excellent_Qa"] and row["excellent_Qc"] else "#9E9E9E" for _, row in scores_df.iterrows()],
        alpha=0.8, edgecolor="k", linewidth=0.3
    )

    for _, row in scores_df.iterrows():
        ax.annotate(row.get("name", ""), (row["Qa"], row["Qc"]), xytext=(4, 4), textcoords="offset points", fontsize=8, alpha=0.8)

    qa_region = build_excellent_region(scores_df[["Qa", "Qc"]], "Qa")
    qc_region = build_excellent_region(scores_df[["Qa", "Qc"]], "Qc")
    ax.axvline(qa_region["excellent_lower"], color="#1F77B4", linestyle="--", linewidth=1.5, alpha=0.8)
    ax.axhline(qc_region["excellent_lower"], color="#D62728", linestyle="--", linewidth=1.5, alpha=0.8)
    ax.fill_betweenx(
        y=np.linspace(scores_df["Qc"].min(), scores_df["Qc"].max(), 200),
        x1=qa_region["excellent_lower"], x2=scores_df["Qa"].max(),
        color="#1F77B4", alpha=0.08
    )
    ax.fill_between(
        x=np.linspace(scores_df["Qa"].min(), scores_df["Qa"].max(), 200),
        y1=qc_region["excellent_lower"], y2=scores_df["Qc"].max(),
        color="#D62728", alpha=0.08
    )

    ax.set_title("Prediction space for candidate amines", fontsize=16)
    ax.set_xlabel("Predicted Qa", fontsize=11)
    ax.set_ylabel("Predicted Qc", fontsize=11)
    style_figure(ax)
    fig.tight_layout()
    fig.savefig(export_dir / "candidate_amine_scatter.png", dpi=400, bbox_inches="tight")
    fig.savefig(export_dir / "candidate_amine_scatter.pdf", bbox_inches="tight")
    plt.close(fig)

    scores_df.to_csv(export_dir / "candidate_predictions_summary.csv", index=False, encoding="utf-8-sig")


def main(mode="train", candidate_file=None):
    setup_output_dir()
    if mode == "train":
        data = pd.read_csv(DATA)
        if len(data) != 189:
            raise RuntimeError(f"Expected 189 rows, found {len(data)}")

        X, train_desc = descriptor_matrix(data.SMILES, data.amine_pKa_mean)
        descriptor_output = pd.concat([
            data.reset_index(drop=True),
            train_desc.drop(columns=["amine_pKa_mean"]).reset_index(drop=True),
        ], axis=1)
        descriptor_output.to_csv(TRAINING_DESCRIPTOR_TABLE, index=False, encoding="utf-8-sig")

        feature_table = train_desc.reset_index(drop=True).copy()
        feature_table.insert(0, "SMILES", data["SMILES"].reset_index(drop=True).astype(str))
        feature_table.to_csv(OUTPUT / "training_feature_matrix.csv", index=False, encoding="utf-8-sig")

        all_folds = []
        all_preds = []
        models = {}
        for target in ["Qa", "Qc"]:
            folds, preds, model = train_target(X, data[target].to_numpy(float), target, OUTPUT)
            all_folds.append(folds)
            all_preds.append(preds)
            models[target] = model
            export_training_plots(folds, preds, target, OUTPUT)

        folds = pd.concat(all_folds, ignore_index=True)
        preds = pd.concat(all_preds, ignore_index=True)
        folds.to_csv(OUTPUT / "nested_cv_fold_metrics.csv", index=False, encoding="utf-8-sig")
        preds.to_csv(OUTPUT / "nested_cv_predictions.csv", index=False, encoding="utf-8-sig")

        summary = folds.groupby("target")[["R2", "RMSE", "MAE", "Spearman"]].agg(["median", "mean", "std"])
        summary.columns = [f"{a}_{b}" for a, b in summary.columns]
        summary.reset_index().to_csv(OUTPUT / "model_summary.csv", index=False, encoding="utf-8-sig")

        pd.DataFrame(compute_fold_split_indices(data)).to_csv(
            OUTPUT / "cv_split_indices.csv",
            index=False,
            encoding="utf-8-sig",
        )

        print(f"Training outputs written to: {OUTPUT}")
        return

    if mode == "predict":
        if candidate_file is None:
            raise ValueError("At least one candidate file must be provided for predict mode")

        models = {
            "Qa": joblib.load(REPO / "pretrained/capacity/RF_Descriptors_Qa.joblib"),
            "Qc": joblib.load(REPO / "pretrained/capacity/RF_Descriptors_Qc.joblib"),
        }
        candidate, feature_df = prepare_candidate_descriptors(candidate_file)
        feature_df = feature_df.copy()
        feature_df.insert(0, "SMILES", candidate["SMILES"].astype(str).reset_index(drop=True))
        feature_df.to_csv(OUTPUT / "candidate_feature_matrix.csv", index=False, encoding="utf-8-sig")

        candidate["Qa"] = models["Qa"].predict(feature_df.drop(columns=["SMILES"]).to_numpy(float))
        candidate["Qc"] = models["Qc"].predict(feature_df.drop(columns=["SMILES"]).to_numpy(float))

        qa_region = build_excellent_region(candidate[["Qa", "Qc"]], "Qa")
        qc_region = build_excellent_region(candidate[["Qa", "Qc"]], "Qc")
        candidate["excellent_Qa"] = candidate["Qa"] >= qa_region["excellent_lower"]
        candidate["excellent_Qc"] = candidate["Qc"] >= qc_region["excellent_lower"]
        candidate["excellent_joint"] = candidate["excellent_Qa"] & candidate["excellent_Qc"]
        candidate.to_csv(OUTPUT / "candidate_amine_predictions.csv", index=False, encoding="utf-8-sig")

        sns.set_theme(style="whitegrid", context="talk")
        fig, ax = plt.subplots(figsize=(7.5, 6.2))
        colors = ["#1A7F5A" if row["excellent_joint"] else "#7A7A7A" for _, row in candidate.iterrows()]
        ax.scatter(candidate["Qa"], candidate["Qc"], s=70, c=colors, edgecolor="black", linewidth=0.35, alpha=0.85)
        ax.axvline(qa_region["excellent_lower"], linestyle="--", color="#1F77B4", linewidth=1.5)
        ax.axhline(qc_region["excellent_lower"], linestyle="--", color="#D62728", linewidth=1.5)
        ax.set_title("Predicted performance space for candidate amines", fontsize=16)
        ax.set_xlabel("Predicted Qa", fontsize=11)
        ax.set_ylabel("Predicted Qc", fontsize=11)
        style_figure(ax)
        fig.tight_layout()
        fig.savefig(OUTPUT / "candidate_amine_scatter.png", dpi=400, bbox_inches="tight")
        fig.savefig(OUTPUT / "candidate_amine_scatter.pdf", bbox_inches="tight")
        plt.close(fig)

        print(f"Candidate predictions written to: {OUTPUT}")
        return

    raise ValueError(f"Unsupported mode: {mode}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train and predict Qa/Qc with descriptor-based random forests.")
    parser.add_argument("--mode", choices=["train", "predict"], default="train")
    parser.add_argument("--candidate-file", nargs="+", type=str, default=None,
                        help="One or more CSV files containing candidate amines with a SMILES column")
    args = parser.parse_args()
    if args.mode == 'predict':
        OUTPUT = HERE / 'outputs/prediction'
    main(args.mode, args.candidate_file)
