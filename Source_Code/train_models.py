"""
Model training & evaluation pipeline for
Personalized Product Recommendation System (AI-ML-081).

All vectorizers, reducers, encoders, CF matrices, and supervised models
are fit strictly on the TRAIN split (zero product_id leakage into val/test).
Saves trained artifacts to Source_Code/models/ and evaluation charts +
metrics.json to Source_Code/outputs/.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import OneHotEncoder, normalize

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
OUTPUTS_DIR = BASE_DIR / "outputs"

SCALER_COLS = [
    "discounted_price",
    "actual_price",
    "discount_percentage",
    "rating_count",
    "price_difference",
    "discount_ratio",
    "log_rating_count",
    "name_length",
    "about_length",
    "review_length",
]
SCALED_COLS = [f"{c}_scaled" for c in SCALER_COLS]

PRIMARY = "#2563EB"
SECONDARY = "#0EA5E9"
ACCENT = "#F59E0B"
SUCCESS = "#10B981"
DANGER = "#EF4444"
PURPLE = "#8B5CF6"
SLATE = "#334155"

plt.rcParams.update(
    {
        "figure.facecolor": "white",
        "axes.facecolor": "#F8FAFC",
        "axes.edgecolor": "#CBD5E1",
        "axes.grid": True,
        "grid.color": "#E2E8F0",
        "grid.linestyle": "--",
        "grid.linewidth": 0.6,
        "axes.titlesize": 12.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
    }
)


def compute_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))
    return {"rmse": round(rmse, 4), "mae": round(mae, 4), "r2": round(r2, 4)}


def compute_bayesian_scores(
    df: pd.DataFrame, global_mean: float, prior_m: float
) -> np.ndarray:
    v = df["rating_count"].to_numpy(dtype=float)
    r = df["rating"].to_numpy(dtype=float)
    return (v / (v + prior_m)) * r + (prior_m / (v + prior_m)) * global_mean


def minmax_norm(arr: np.ndarray) -> np.ndarray:
    lo, hi = float(np.min(arr)), float(np.max(arr))
    if hi - lo < 1e-12:
        return np.zeros_like(arr, dtype=float)
    return (arr - lo) / (hi - lo)


def evaluate_cold_start_ranking(
    train_inter: pd.DataFrame,
    eval_inter: pd.DataFrame,
    train_products: pd.DataFrame,
    eval_products: pd.DataFrame,
    tfidf_train: csr_matrix,
    tfidf_eval: csr_matrix,
    eval_bayesian: np.ndarray,
    eval_pred_rating: np.ndarray,
    k: int = 10,
) -> Dict:
    """
    Honest cold-start evaluation for returning users (present in train AND eval split).
    Since product_ids in eval never appear in train, pure CF cannot score them.
    We evaluate Popularity, Content-Based (user train TF-IDF profile), Hybrid, and Random
    on ranking each returning user's held-out eval products among all eval products.
    """
    train_pid_to_idx = {pid: i for i, pid in enumerate(train_products["product_id"])}
    eval_pid_to_idx = {pid: i for i, pid in enumerate(eval_products["product_id"])}

    train_user_prods = train_inter.groupby("user_id")["product_id"].apply(list).to_dict()
    eval_user_prods = eval_inter.groupby("user_id")["product_id"].apply(set).to_dict()

    returning_users = sorted(set(train_user_prods.keys()) & set(eval_user_prods.keys()))
    if not returning_users:
        return {"returning_users_evaluated": 0, "k": k, "strategies": {}}

    n_eval = len(eval_products)
    pop_norm = minmax_norm(eval_bayesian)
    pred_norm = minmax_norm(eval_pred_rating)

    # Pre-normalize evaluation TF-IDF rows
    tfidf_eval_dense = tfidf_eval
    eval_categories = eval_products["main_category"].to_numpy()

    strategies = ["random", "popularity", "content_based", "hybrid"]
    acc = {s: {"hit": [], "precision": [], "recall": [], "ndcg": [], "cat_match": []} for s in strategies}

    rng = np.random.default_rng(42)

    for uid in returning_users:
        train_pids = [p for p in train_user_prods[uid] if p in train_pid_to_idx]
        true_eval_pids = [p for p in eval_user_prods[uid] if p in eval_pid_to_idx]
        if not train_pids or not true_eval_pids:
            continue

        true_idx_set = {eval_pid_to_idx[p] for p in true_eval_pids}
        train_idxs = [train_pid_to_idx[p] for p in train_pids]
        user_cats = set(train_products.iloc[train_idxs]["main_category"].tolist())

        # User content profile = mean TF-IDF vector of train-reviewed products
        user_vec = np.asarray(tfidf_train[train_idxs].mean(axis=0))
        content_scores = cosine_similarity(user_vec, tfidf_eval_dense).ravel()
        content_norm = minmax_norm(content_scores)

        score_map = {
            "random": rng.random(n_eval),
            "popularity": pop_norm,
            "content_based": content_scores,
            "hybrid": 0.65 * content_norm + 0.20 * pred_norm + 0.15 * pop_norm,
        }

        ideal_hits = min(len(true_idx_set), k)
        idcg = sum(1.0 / np.log2(rank + 2) for rank in range(ideal_hits))

        for s in strategies:
            topk = np.argsort(-score_map[s])[:k]
            hits = [1 if idx in true_idx_set else 0 for idx in topk]
            hit_sum = sum(hits)
            dcg = sum(h / np.log2(rank + 2) for rank, h in enumerate(hits))
            cat_match = float(np.mean([1.0 if eval_categories[idx] in user_cats else 0.0 for idx in topk]))

            acc[s]["hit"].append(1.0 if hit_sum > 0 else 0.0)
            acc[s]["precision"].append(hit_sum / k)
            acc[s]["recall"].append(hit_sum / len(true_idx_set))
            acc[s]["ndcg"].append(dcg / idcg if idcg > 0 else 0.0)
            acc[s]["cat_match"].append(cat_match)

    summary = {}
    for s in strategies:
        summary[s] = {
            f"hit_at_{k}": round(float(np.mean(acc[s]["hit"])), 4),
            f"precision_at_{k}": round(float(np.mean(acc[s]["precision"])), 4),
            f"recall_at_{k}": round(float(np.mean(acc[s]["recall"])), 4),
            f"ndcg_at_{k}": round(float(np.mean(acc[s]["ndcg"])), 4),
            f"category_match_at_{k}": round(float(np.mean(acc[s]["cat_match"])), 4),
        }

    return {
        "returning_users_evaluated": int(len(acc["content_based"]["hit"])),
        "candidate_unseen_products": int(n_eval),
        "k": int(k),
        "strategies": summary,
    }


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 68)
    print("AI-ML-081: Training & Evaluating Recommendation Models")
    print("=" * 68)

    products = pd.read_csv(DATA_DIR / "products_catalog.csv")
    train_products = pd.read_csv(DATA_DIR / "train_products.csv")
    val_products = pd.read_csv(DATA_DIR / "val_products.csv")
    test_products = pd.read_csv(DATA_DIR / "test_products.csv")
    train_inter = pd.read_csv(DATA_DIR / "train_interactions.csv")
    val_inter = pd.read_csv(DATA_DIR / "val_interactions.csv")
    test_inter = pd.read_csv(DATA_DIR / "test_interactions.csv")

    # Fill any empty text after CSV round-trip
    for df in (products, train_products, val_products, test_products):
        df["combined_text"] = df["combined_text"].fillna("").astype(str)
        df["main_category"] = df["main_category"].fillna("Unknown").astype(str)

    # ------------------------------------------------------------------
    # 1. Fit TF-IDF Vectorizer strictly on TRAIN products
    # ------------------------------------------------------------------
    tfidf = TfidfVectorizer(
        max_features=5000,
        ngram_range=(1, 2),
        stop_words="english",
        sublinear_tf=True,
        min_df=2,
    )
    tfidf_train = tfidf.fit_transform(train_products["combined_text"])
    tfidf_val = tfidf.transform(val_products["combined_text"])
    tfidf_test = tfidf.transform(test_products["combined_text"])
    tfidf_catalog = tfidf.transform(products["combined_text"])
    print(f"TF-IDF fit on train: vocab={len(tfidf.vocabulary_)}, train_matrix={tfidf_train.shape}")

    # ------------------------------------------------------------------
    # 2. Build Feature Matrix for Supervised Rating Prediction (Train-Fit)
    # ------------------------------------------------------------------
    svd_rating = TruncatedSVD(n_components=40, random_state=42)
    text_svd_train = svd_rating.fit_transform(tfidf_train)
    text_svd_val = svd_rating.transform(tfidf_val)
    text_svd_test = svd_rating.transform(tfidf_test)
    text_svd_catalog = svd_rating.transform(tfidf_catalog)

    ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    cat_train = ohe.fit_transform(train_products[["main_category"]])
    cat_val = ohe.transform(val_products[["main_category"]])
    cat_test = ohe.transform(test_products[["main_category"]])
    cat_catalog = ohe.transform(products[["main_category"]])

    num_train = train_products[SCALED_COLS].to_numpy(dtype=float)
    num_val = val_products[SCALED_COLS].to_numpy(dtype=float)
    num_test = test_products[SCALED_COLS].to_numpy(dtype=float)
    num_catalog = products[SCALED_COLS].to_numpy(dtype=float)

    X_train = np.hstack([num_train, cat_train, text_svd_train])
    X_val = np.hstack([num_val, cat_val, text_svd_val])
    X_test = np.hstack([num_test, cat_test, text_svd_test])
    X_catalog = np.hstack([num_catalog, cat_catalog, text_svd_catalog])

    y_train = train_products["rating"].to_numpy(dtype=float)
    y_val = val_products["rating"].to_numpy(dtype=float)
    y_test = test_products["rating"].to_numpy(dtype=float)

    # Feature names for interpretability chart
    feature_names = (
        SCALER_COLS
        + [f"cat_{c}" for c in ohe.categories_[0]]
        + [f"tfidf_svd_{i}" for i in range(text_svd_train.shape[1])]
    )

    # ------------------------------------------------------------------
    # 3. Train & Compare Rating Prediction Models
    # ------------------------------------------------------------------
    models = {
        "Baseline (Train Mean)": None,
        "Ridge Regression": Ridge(alpha=10.0),
        "Random Forest": RandomForestRegressor(
            n_estimators=220, max_depth=12, min_samples_leaf=3, random_state=42, n_jobs=-1
        ),
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=180, max_depth=4, learning_rate=0.05, subsample=0.85, random_state=42
        ),
    }

    rating_results = {}
    trained_models = {}
    val_preds = {}
    test_preds = {}
    train_mean_rating = float(np.mean(y_train))

    for name, model in models.items():
        if model is None:
            vp = np.full_like(y_val, train_mean_rating)
            tp = np.full_like(y_test, train_mean_rating)
        else:
            model.fit(X_train, y_train)
            vp = np.clip(model.predict(X_val), 1.0, 5.0)
            tp = np.clip(model.predict(X_test), 1.0, 5.0)
            trained_models[name] = model

        val_preds[name] = vp
        test_preds[name] = tp
        rating_results[name] = {
            "val": compute_regression_metrics(y_val, vp),
            "test": compute_regression_metrics(y_test, tp),
        }
        print(
            f"  {name:24s} | Val RMSE={rating_results[name]['val']['rmse']:.4f}, "
            f"MAE={rating_results[name]['val']['mae']:.4f}, R2={rating_results[name]['val']['r2']:.4f} | "
            f"Test RMSE={rating_results[name]['test']['rmse']:.4f}, "
            f"MAE={rating_results[name]['test']['mae']:.4f}, R2={rating_results[name]['test']['r2']:.4f}"
        )

    # Select best model by lowest Val RMSE (excluding baseline if possible)
    best_model_name = min(trained_models.keys(), key=lambda m: rating_results[m]["val"]["rmse"])
    best_model = trained_models[best_model_name]
    print(f"Best rating model (by Val RMSE): {best_model_name}")

    # Predict ratings across catalog for hybrid scoring
    catalog_pred_rating = np.clip(best_model.predict(X_catalog), 1.0, 5.0)

    # ------------------------------------------------------------------
    # 4. Popularity Engine (Bayesian Weighted Rating fit on TRAIN)
    # ------------------------------------------------------------------
    global_mean = float(train_products["rating"].mean())
    prior_m = float(train_products["rating_count"].quantile(0.50))  # median review count prior
    catalog_bayesian = compute_bayesian_scores(products, global_mean, prior_m)
    val_bayesian = compute_bayesian_scores(val_products, global_mean, prior_m)
    test_bayesian = compute_bayesian_scores(test_products, global_mean, prior_m)

    # ------------------------------------------------------------------
    # 5. Collaborative Filtering Engine (Train Interactions Matrix + SVD)
    # ------------------------------------------------------------------
    cf_users = sorted(train_inter["user_id"].unique().tolist())
    cf_items = sorted(train_inter["product_id"].unique().tolist())
    u2i = {u: i for i, u in enumerate(cf_users)}
    p2i = {p: i for i, p in enumerate(cf_items)}

    rows = train_inter["user_id"].map(u2i).to_numpy()
    cols = train_inter["product_id"].map(p2i).to_numpy()
    vals = train_inter["rating"].to_numpy(dtype=float)

    user_item_matrix = csr_matrix((vals, (rows, cols)), shape=(len(cf_users), len(cf_items)))
    sparsity = 1.0 - (user_item_matrix.nnz / (user_item_matrix.shape[0] * user_item_matrix.shape[1]))

    n_cf_components = min(30, min(user_item_matrix.shape) - 1)
    cf_svd = TruncatedSVD(n_components=n_cf_components, random_state=42)
    user_factors = cf_svd.fit_transform(user_item_matrix)
    item_factors = cf_svd.components_.T
    # Normalize for cosine-style CF similarity
    user_factors_norm = normalize(user_factors)
    item_factors_norm = normalize(item_factors)

    print(
        f"CF matrix (train only): shape={user_item_matrix.shape}, nnz={user_item_matrix.nnz}, "
        f"sparsity={sparsity*100:.4f}%, SVD components={n_cf_components}"
    )

    # ------------------------------------------------------------------
    # 6. Cold-Start Ranking Evaluation on Val & Test (Returning Users)
    # ------------------------------------------------------------------
    val_ranking = evaluate_cold_start_ranking(
        train_inter=train_inter,
        eval_inter=val_inter,
        train_products=train_products,
        eval_products=val_products,
        tfidf_train=tfidf_train,
        tfidf_eval=tfidf_val,
        eval_bayesian=val_bayesian,
        eval_pred_rating=val_preds[best_model_name],
        k=10,
    )
    test_ranking = evaluate_cold_start_ranking(
        train_inter=train_inter,
        eval_inter=test_inter,
        train_products=train_products,
        eval_products=test_products,
        tfidf_train=tfidf_train,
        tfidf_eval=tfidf_test,
        eval_bayesian=test_bayesian,
        eval_pred_rating=test_preds[best_model_name],
        k=10,
    )
    print("\nCold-start Top-10 ranking on TEST (unseen product_ids, returning users):")
    print(f"  Returning users evaluated: {test_ranking['returning_users_evaluated']}")
    for s, m in test_ranking["strategies"].items():
        print(f"    {s:15s}: {m}")

    # ------------------------------------------------------------------
    # 7. Save Model Artifacts
    # ------------------------------------------------------------------
    joblib.dump(tfidf, MODELS_DIR / "tfidf_vectorizer.joblib")
    joblib.dump(tfidf_catalog, MODELS_DIR / "tfidf_catalog_matrix.joblib")
    joblib.dump(svd_rating, MODELS_DIR / "svd_rating_text.joblib")
    joblib.dump(ohe, MODELS_DIR / "category_ohe.joblib")
    joblib.dump(best_model, MODELS_DIR / "best_rating_model.joblib")
    joblib.dump(
        {
            "user_item_matrix": user_item_matrix,
            "cf_users": cf_users,
            "cf_items": cf_items,
            "u2i": u2i,
            "p2i": p2i,
            "cf_svd": cf_svd,
            "user_factors_norm": user_factors_norm,
            "item_factors_norm": item_factors_norm,
            "sparsity": float(sparsity),
        },
        MODELS_DIR / "collaborative_filtering.joblib",
    )
    joblib.dump(
        {
            "global_mean": global_mean,
            "prior_m": prior_m,
            "catalog_bayesian": catalog_bayesian,
            "catalog_pred_rating": catalog_pred_rating,
            "numeric_catalog_norm": normalize(num_catalog),
            "best_model_name": best_model_name,
        },
        MODELS_DIR / "catalog_scores.joblib",
    )

    # ------------------------------------------------------------------
    # 8. Evaluation Charts (12, 13, 14)
    # ------------------------------------------------------------------
    # Chart 12: Rating model comparison (RMSE & MAE)
    model_names = list(rating_results.keys())
    val_rmse = [rating_results[m]["val"]["rmse"] for m in model_names]
    test_rmse = [rating_results[m]["test"]["rmse"] for m in model_names]
    val_mae = [rating_results[m]["val"]["mae"] for m in model_names]
    test_mae = [rating_results[m]["test"]["mae"] for m in model_names]

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))
    x = np.arange(len(model_names))
    w = 0.36
    b1 = axes[0].bar(x - w / 2, val_rmse, w, label="Val RMSE", color=PRIMARY)
    b2 = axes[0].bar(x + w / 2, test_rmse, w, label="Test RMSE", color=SECONDARY)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([m.replace(" ", "\n") for m in model_names], fontsize=9)
    axes[0].set_ylabel("RMSE (Lower is Better)")
    axes[0].set_title("Rating Prediction RMSE (Unseen product_ids)")
    axes[0].legend(frameon=True, facecolor="white")
    for b in list(b1) + list(b2):
        h = b.get_height()
        axes[0].text(b.get_x() + b.get_width() / 2, h + 0.004, f"{h:.3f}", ha="center", fontsize=8.2)

    b3 = axes[1].bar(x - w / 2, val_mae, w, label="Val MAE", color=SUCCESS)
    b4 = axes[1].bar(x + w / 2, test_mae, w, label="Test MAE", color=ACCENT)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([m.replace(" ", "\n") for m in model_names], fontsize=9)
    axes[1].set_ylabel("MAE (Lower is Better)")
    axes[1].set_title("Rating Prediction MAE (Unseen product_ids)")
    axes[1].legend(frameon=True, facecolor="white")
    for b in list(b3) + list(b4):
        h = b.get_height()
        axes[1].text(b.get_x() + b.get_width() / 2, h + 0.004, f"{h:.3f}", ha="center", fontsize=8.2)

    fig.suptitle("AI-ML-081 • Cold-Start Rating Model Comparison", fontsize=14, fontweight="bold", y=1.03)
    fig.savefig(OUTPUTS_DIR / "12_rating_model_comparison.png", dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # Chart 13: Best model diagnostics (Actual vs Predicted & Feature Importance / Coefs)
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))
    best_tp = test_preds[best_model_name]
    axes[0].scatter(y_test, best_tp, alpha=0.55, s=30, color=PRIMARY, edgecolors="none")
    lo, hi = min(y_test.min(), best_tp.min()) - 0.1, max(y_test.max(), best_tp.max()) + 0.1
    axes[0].plot([lo, hi], [lo, hi], color=DANGER, linestyle="--", linewidth=1.6, label="Perfect Prediction")
    axes[0].set_title(f"{best_model_name}\nActual vs Predicted Rating (Test Split)")
    axes[0].set_xlabel("Actual Rating")
    axes[0].set_ylabel("Predicted Rating")
    axes[0].legend(frameon=True, facecolor="white")

    if hasattr(best_model, "feature_importances_"):
        importances = best_model.feature_importances_
        title = f"Top 15 Feature Importances ({best_model_name})"
    elif hasattr(best_model, "coef_"):
        importances = np.abs(best_model.coef_)
        title = f"Top 15 |Coefficients| ({best_model_name})"
    else:
        importances = np.zeros(len(feature_names))
        title = "Feature Importances"

    top_idx = np.argsort(importances)[-15:]
    axes[1].barh([feature_names[i] for i in top_idx], importances[top_idx], color=PURPLE)
    axes[1].set_title(title)
    axes[1].set_xlabel("Importance Score")
    fig.suptitle("AI-ML-081 • Best Rating Model Diagnostics", fontsize=14, fontweight="bold", y=1.03)
    fig.savefig(OUTPUTS_DIR / "13_best_model_diagnostics.png", dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # Chart 14: Cold-start recommendation ranking evaluation on Test split
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))
    strats = list(test_ranking["strategies"].keys())
    if strats:
        hit10 = [test_ranking["strategies"][s]["hit_at_10"] for s in strats]
        ndcg10 = [test_ranking["strategies"][s]["ndcg_at_10"] for s in strats]
        catm10 = [test_ranking["strategies"][s]["category_match_at_10"] for s in strats]
        x = np.arange(len(strats))
        w = 0.35
        b1 = axes[0].bar(x - w / 2, hit10, w, label="Hit@10", color=PRIMARY)
        b2 = axes[0].bar(x + w / 2, ndcg10, w, label="NDCG@10", color=SUCCESS)
        axes[0].set_xticks(x)
        axes[0].set_xticklabels([s.replace("_", "\n").title() for s in strats])
        axes[0].set_ylabel("Score")
        axes[0].set_title(
            f"Test Cold-Start Hit@10 & NDCG@10\n(n={test_ranking['returning_users_evaluated']} returning users)"
        )
        axes[0].legend(frameon=True, facecolor="white")
        for b in list(b1) + list(b2):
            h = b.get_height()
            axes[0].text(b.get_x() + b.get_width() / 2, h + 0.005, f"{h:.3f}", ha="center", fontsize=8.2)

        bars = axes[1].bar([s.replace("_", "\n").title() for s in strats], catm10, color=[SLATE, ACCENT, SECONDARY, PURPLE], width=0.55)
        axes[1].set_ylim(0, min(1.05, max(catm10) * 1.25 + 0.05))
        axes[1].set_ylabel("Fraction Matching User's History Category")
        axes[1].set_title("Top-10 Category Relevance (Test Split)")
        for b, val in zip(bars, catm10):
            axes[1].text(b.get_x() + b.get_width() / 2, val + 0.015, f"{val:.3f}", ha="center", fontsize=9)
    fig.suptitle("AI-ML-081 • Recommendation Strategy Evaluation (Cold-Start Test)", fontsize=14, fontweight="bold", y=1.03)
    fig.savefig(OUTPUTS_DIR / "14_recommender_evaluation.png", dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    metrics = {
        "project": "Personalized Product Recommendation System (AI-ML-081)",
        "best_rating_model": best_model_name,
        "rating_models": rating_results,
        "bayesian_popularity_params": {
            "global_mean_train": round(global_mean, 4),
            "prior_m_median_rating_count_train": round(prior_m, 2),
        },
        "tfidf_config": {
            "max_features": 5000,
            "ngram_range": [1, 2],
            "vocab_size_fit_on_train": int(len(tfidf.vocabulary_)),
        },
        "collaborative_filtering": {
            "matrix_shape": [int(user_item_matrix.shape[0]), int(user_item_matrix.shape[1])],
            "non_zero_interactions": int(user_item_matrix.nnz),
            "sparsity_pct": round(float(sparsity * 100.0), 4),
            "svd_components": int(n_cf_components),
            "cold_start_note": (
                "Because the 70/15/15 split isolates product_id across splits, pure CF "
                "cannot directly score unseen val/test products; Hybrid combines Content-Based "
                "TF-IDF profiles, CF scores (for train-catalog items), ML predicted ratings, "
                "and Bayesian popularity."
            ),
        },
        "cold_start_ranking_val": val_ranking,
        "cold_start_ranking_test": test_ranking,
    }
    with open(OUTPUTS_DIR / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print("\nSaved model artifacts to Source_Code/models/ and metrics + charts to Source_Code/outputs/.")


if __name__ == "__main__":
    main()
