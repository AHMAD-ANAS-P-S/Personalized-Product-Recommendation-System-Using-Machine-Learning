"""
Comprehensive model training, validation tuning, 5-fold Group CV,
classification diagnostics, SVD size curve, and LOFO feature importance
for Personalized Product Recommendation System (AI-ML-081).

Models trained & evaluated (all fit strictly on TRAIN; tuned strictly on VAL):
  0. Global-Average Baseline
  1. TF-IDF (stop_words="english", ngram_range=(1,2), max_df=0.95, min_df=2) + Cosine
  2. User-Item Matrix + TruncatedSVD(50) + NearestNeighbors(metric="cosine", n_neighbors=10)
  3. Item-Based Cosine Similarity (user-item matrix columns)
  4. Hybrid Recommender: 0.6 * rating_model + 0.4 * similarity_rating (explicitly documented)

Stated fallback for unseen products / users:
  - Collaborative models (SVD+NN, Item-Based Cosine): when product_id is not in train matrix,
    fall back to the user's train mean rating if returning user, else global train mean rating.
  - TF-IDF + Cosine: when user_id is unseen in train or max positive cosine similarity == 0,
    fall back to train main_category mean rating if known, else global train mean rating.
  - Hybrid: uses supervised ML rating predictor (works on unseen products directly) with weight
    0.6 + TF-IDF similarity-weighted rating (same fallback) with weight 0.4.

Never fabricates or modifies metrics to meet targets.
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
from scipy.sparse import csr_matrix
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import GroupKFold
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import OneHotEncoder, StandardScaler

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
OUTPUTS_DIR = BASE_DIR / "outputs"

GOOD_THRESHOLD = 4.0
HYBRID_W_RATING = 0.6
HYBRID_W_SIM = 0.4

NUMERIC_COLS = [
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

COLORS = {
    "primary": "#2563EB",
    "secondary": "#0EA5E9",
    "accent": "#F59E0B",
    "success": "#10B981",
    "danger": "#EF4444",
    "purple": "#8B5CF6",
    "slate": "#334155",
}

plt.rcParams.update(
    {
        "figure.facecolor": "white",
        "axes.facecolor": "#F8FAFC",
        "axes.edgecolor": "#CBD5E1",
        "axes.grid": True,
        "grid.color": "#E2E8F0",
        "grid.linestyle": "--",
        "grid.linewidth": 0.6,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
    }
)


# ---------------------------------------------------------------------------
# Metrics helpers
# ---------------------------------------------------------------------------
def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mse = float(mean_squared_error(y_true, y_pred))
    rmse = float(np.sqrt(mse))
    mae = float(mean_absolute_error(y_true, y_pred))
    acc_05 = float(np.mean(np.abs(y_true - y_pred) <= 0.5))
    return {
        "mae": round(mae, 4),
        "rmse": round(rmse, 4),
        "mse": round(mse, 4),
        "accuracy_within_0_5": round(acc_05, 4),
    }


def classification_metrics(
    y_true_rating: np.ndarray,
    y_pred_rating: np.ndarray,
    threshold: float = GOOD_THRESHOLD,
) -> Dict:
    y_true_bin = (np.asarray(y_true_rating) >= threshold).astype(int)
    y_pred_bin = (np.asarray(y_pred_rating) >= threshold).astype(int)
    prec = float(precision_score(y_true_bin, y_pred_bin, zero_division=0))
    rec = float(recall_score(y_true_bin, y_pred_bin, zero_division=0))
    f1 = float(f1_score(y_true_bin, y_pred_bin, zero_division=0))
    cm = confusion_matrix(y_true_bin, y_pred_bin, labels=[0, 1]).tolist()
    # Handle degenerate constant score safely
    if len(np.unique(y_true_bin)) > 1:
        auc = float(roc_auc_score(y_true_bin, y_pred_rating))
    else:
        auc = float("nan")
    return {
        "threshold": threshold,
        "positive_label": f"rating >= {threshold}",
        "positive_rate_true": round(float(y_true_bin.mean()), 4),
        "positive_rate_pred": round(float(y_pred_bin.mean()), 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "roc_auc": round(auc, 4) if not np.isnan(auc) else None,
        "confusion_matrix": cm,  # [[TN, FP], [FN, TP]]
    }


# ---------------------------------------------------------------------------
# Feature pipeline builder (strictly fit on train slice)
# ---------------------------------------------------------------------------
def build_tfidf_vectorizer() -> TfidfVectorizer:
    return TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2),
        max_df=0.95,
        min_df=2,
        sublinear_tf=True,
    )


def fit_product_features(
    train_products: pd.DataFrame,
    eval_dfs: List[pd.DataFrame],
    drop_feature: str | None = None,
    n_svd_text: int = 40,
) -> Tuple[np.ndarray, List[np.ndarray], Dict]:
    """Fit scaler, OHE, TF-IDF, and text SVD strictly on train_products."""
    num_cols = [c for c in NUMERIC_COLS if c != drop_feature]
    use_cat = drop_feature != "main_category_ohe"
    use_text = drop_feature != "tfidf_text_svd"

    parts_train: List[np.ndarray] = []
    parts_eval: List[List[np.ndarray]] = [[] for _ in eval_dfs]
    artifacts: Dict = {"num_cols": num_cols, "use_cat": use_cat, "use_text": use_text}

    if num_cols:
        scaler = StandardScaler()
        parts_train.append(scaler.fit_transform(train_products[num_cols].to_numpy(dtype=float)))
        for idx, df in enumerate(eval_dfs):
            parts_eval[idx].append(scaler.transform(df[num_cols].to_numpy(dtype=float)))
        artifacts["scaler"] = scaler

    if use_cat:
        ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        parts_train.append(ohe.fit_transform(train_products[["main_category"]]))
        for idx, df in enumerate(eval_dfs):
            parts_eval[idx].append(ohe.transform(df[["main_category"]]))
        artifacts["ohe"] = ohe

    if use_text:
        tfidf = build_tfidf_vectorizer()
        tf_tr = tfidf.fit_transform(train_products["combined_text"].fillna(""))
        n_comp = min(n_svd_text, max(2, tf_tr.shape[1] - 1), max(2, tf_tr.shape[0] - 1))
        svd = TruncatedSVD(n_components=n_comp, random_state=42)
        parts_train.append(svd.fit_transform(tf_tr))
        for idx, df in enumerate(eval_dfs):
            tf_ev = tfidf.transform(df["combined_text"].fillna(""))
            parts_eval[idx].append(svd.transform(tf_ev))
        artifacts["tfidf"] = tfidf
        artifacts["svd_text"] = svd

    X_train = np.hstack(parts_train)
    X_evals = [np.hstack(p) for p in parts_eval]
    return X_train, X_evals, artifacts


# ---------------------------------------------------------------------------
# Recommender Model (1): TF-IDF + Cosine similarity rating predictor
# ---------------------------------------------------------------------------
def predict_tfidf_cosine(
    eval_inter: pd.DataFrame,
    train_products: pd.DataFrame,
    eval_products: pd.DataFrame,
    tfidf_train: csr_matrix,
    tfidf_eval: csr_matrix,
    train_inter: pd.DataFrame,
    global_mean: float,
    cat_means: Dict[str, float],
    top_k_sim: int = 10,
) -> Tuple[np.ndarray, Dict]:
    """
    For each (user_id, product_id) row in eval_inter:
      - If user_id has train history, compute cosine similarity between target product
        and user's train-reviewed products; take similarity-weighted rating average
        (using positive similarities, up to top_k_sim).
      - Fallback when user is unseen or max positive similarity == 0:
        train main_category mean rating, else global train mean rating.
    """
    train_pid_to_idx = {p: i for i, p in enumerate(train_products["product_id"])}
    eval_pid_to_idx = {p: i for i, p in enumerate(eval_products["product_id"])}

    # Build user -> list of (train_product_idx, rating)
    user_hist: Dict[str, List[Tuple[int, float]]] = {}
    for uid, pid, r in zip(train_inter["user_id"], train_inter["product_id"], train_inter["rating"]):
        if pid in train_pid_to_idx:
            user_hist.setdefault(uid, []).append((train_pid_to_idx[pid], float(r)))

    # Precompute similarity matrix (eval_products x train_products) once for speed
    sim_matrix = cosine_similarity(tfidf_eval, tfidf_train)

    preds = np.empty(len(eval_inter), dtype=float)
    n_sim_used = 0
    n_cat_fallback = 0
    n_global_fallback = 0

    for i, (uid, pid, cat) in enumerate(
        zip(eval_inter["user_id"], eval_inter["product_id"], eval_inter["main_category"])
    ):
        hist = user_hist.get(uid)
        e_idx = eval_pid_to_idx.get(pid)
        if hist and e_idx is not None:
            pairs = []
            for t_idx, rating in hist:
                s = float(sim_matrix[e_idx, t_idx])
                if s > 0.0:
                    pairs.append((s, rating))
            if pairs:
                pairs.sort(key=lambda x: x[0], reverse=True)
                pairs = pairs[:top_k_sim]
                w_sum = sum(s for s, _ in pairs)
                preds[i] = sum(s * r for s, r in pairs) / w_sum
                n_sim_used += 1
                continue
        if cat in cat_means:
            preds[i] = cat_means[cat]
            n_cat_fallback += 1
        else:
            preds[i] = global_mean
            n_global_fallback += 1

    preds = np.clip(preds, 1.0, 5.0)
    stats = {
        "similarity_predicted_rows": n_sim_used,
        "category_fallback_rows": n_cat_fallback,
        "global_mean_fallback_rows": n_global_fallback,
        "coverage_pct": round(100.0 * n_sim_used / max(1, len(eval_inter)), 2),
    }
    return preds, stats


# ---------------------------------------------------------------------------
# Recommender Model (2): User-Item Matrix + SVD(50) + NearestNeighbors(cosine, 10)
# ---------------------------------------------------------------------------
def build_user_item_matrix(train_inter: pd.DataFrame):
    users = sorted(train_inter["user_id"].unique().tolist())
    items = sorted(train_inter["product_id"].unique().tolist())
    u2i = {u: i for i, u in enumerate(users)}
    p2i = {p: i for i, p in enumerate(items)}
    rows = train_inter["user_id"].map(u2i).to_numpy()
    cols = train_inter["product_id"].map(p2i).to_numpy()
    vals = train_inter["rating"].to_numpy(dtype=float)
    mat = csr_matrix((vals, (rows, cols)), shape=(len(users), len(items)))
    user_means = train_inter.groupby("user_id")["rating"].mean().to_dict()
    return mat, users, items, u2i, p2i, user_means


def fit_svd_nn(
    mat: csr_matrix, n_components: int = 50, n_neighbors: int = 10
) -> Tuple[TruncatedSVD, np.ndarray, np.ndarray, NearestNeighbors]:
    n_comp = min(n_components, min(mat.shape) - 1)
    svd = TruncatedSVD(n_components=n_comp, random_state=42)
    user_factors = svd.fit_transform(mat)
    item_factors = svd.components_.T
    k = min(n_neighbors, mat.shape[0])
    nn = NearestNeighbors(metric="cosine", n_neighbors=k, algorithm="brute")
    nn.fit(user_factors)
    return svd, user_factors, item_factors, nn


def predict_svd_nn(
    eval_inter: pd.DataFrame,
    mat: csr_matrix,
    u2i: Dict[str, int],
    p2i: Dict[str, int],
    user_factors: np.ndarray,
    nn: NearestNeighbors,
    user_means: Dict[str, float],
    global_mean: float,
) -> Tuple[np.ndarray, Dict]:
    """
    Predict ratings via SVD(50) + NearestNeighbors(cosine, 10) on train users.
    Stated fallback when product is unseen or no neighbor rated the product:
      user train mean rating (if returning user), else global train mean rating.
    """
    mat_csc = mat.tocsc()
    # Precompute neighbor indices & weights for unique known users in eval_inter
    eval_known_users = sorted(set(eval_inter["user_id"]) & set(u2i.keys()))
    neighbor_cache: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    if eval_known_users:
        idxs = [u2i[u] for u in eval_known_users]
        dists, nbrs = nn.kneighbors(user_factors[idxs])
        sims = np.clip(1.0 - dists, 0.0, 1.0)
        for u, nbr_row, sim_row in zip(eval_known_users, nbrs, sims):
            neighbor_cache[u] = (nbr_row, sim_row)

    preds = np.empty(len(eval_inter), dtype=float)
    n_cf = 0
    n_user_fb = 0
    n_global_fb = 0

    for i, (uid, pid) in enumerate(zip(eval_inter["user_id"], eval_inter["product_id"])):
        if uid in u2i and pid in p2i:
            col = p2i[pid]
            nbrs, sims = neighbor_cache[uid]
            # Extract ratings of neighbors for this column
            col_ratings = mat_csc[nbrs, col].toarray().ravel()
            mask = (col_ratings > 0) & (sims > 0) & (nbrs != u2i[uid])
            if np.any(mask):
                preds[i] = float(np.sum(sims[mask] * col_ratings[mask]) / np.sum(sims[mask]))
                n_cf += 1
                continue
        if uid in user_means:
            preds[i] = float(user_means[uid])
            n_user_fb += 1
        else:
            preds[i] = global_mean
            n_global_fb += 1

    preds = np.clip(preds, 1.0, 5.0)
    stats = {
        "cf_predicted_rows": n_cf,
        "user_mean_fallback_rows": n_user_fb,
        "global_mean_fallback_rows": n_global_fb,
        "coverage_pct": round(100.0 * n_cf / max(1, len(eval_inter)), 2),
    }
    return preds, stats


# ---------------------------------------------------------------------------
# Recommender Model (3): Item-Based Cosine Similarity (user-item matrix)
# ---------------------------------------------------------------------------
def predict_item_cosine(
    eval_inter: pd.DataFrame,
    mat: csr_matrix,
    u2i: Dict[str, int],
    p2i: Dict[str, int],
    item_sim: np.ndarray,
    user_means: Dict[str, float],
    global_mean: float,
    top_k: int = 10,
) -> Tuple[np.ndarray, Dict]:
    """
    Item-based collaborative cosine similarity.
    Stated fallback when product_id is unseen or user has no co-rated items:
      user train mean rating (if returning user), else global train mean rating.
    """
    mat_csr = mat.tocsr()
    preds = np.empty(len(eval_inter), dtype=float)
    n_cf = 0
    n_user_fb = 0
    n_global_fb = 0

    for i, (uid, pid) in enumerate(zip(eval_inter["user_id"], eval_inter["product_id"])):
        if uid in u2i and pid in p2i:
            u_row = mat_csr[u2i[uid]]
            rated_cols = u_row.indices
            rated_vals = u_row.data
            target_col = p2i[pid]
            mask = rated_cols != target_col
            rated_cols = rated_cols[mask]
            rated_vals = rated_vals[mask]
            if len(rated_cols) > 0:
                sims = item_sim[target_col, rated_cols]
                pos = sims > 0
                if np.any(pos):
                    s_pos = sims[pos]
                    v_pos = rated_vals[pos]
                    if len(s_pos) > top_k:
                        top_idx = np.argsort(-s_pos)[:top_k]
                        s_pos = s_pos[top_idx]
                        v_pos = v_pos[top_idx]
                    preds[i] = float(np.sum(s_pos * v_pos) / np.sum(s_pos))
                    n_cf += 1
                    continue
        if uid in user_means:
            preds[i] = float(user_means[uid])
            n_user_fb += 1
        else:
            preds[i] = global_mean
            n_global_fb += 1

    preds = np.clip(preds, 1.0, 5.0)
    stats = {
        "cf_predicted_rows": n_cf,
        "user_mean_fallback_rows": n_user_fb,
        "global_mean_fallback_rows": n_global_fb,
        "coverage_pct": round(100.0 * n_cf / max(1, len(eval_inter)), 2),
    }
    return preds, stats


# ---------------------------------------------------------------------------
# Regressor tuning (strictly on validation set)
# ---------------------------------------------------------------------------
def tune_rating_model_on_val(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
) -> Tuple[str, object, Dict, List[Dict]]:
    candidates = [
        ("Ridge(alpha=1)", Ridge(alpha=1.0)),
        ("Ridge(alpha=10)", Ridge(alpha=10.0)),
        ("Ridge(alpha=50)", Ridge(alpha=50.0)),
        (
            "RandomForest(d=10,n=200)",
            RandomForestRegressor(n_estimators=200, max_depth=10, min_samples_leaf=3, random_state=42, n_jobs=-1),
        ),
        (
            "RandomForest(d=14,n=250)",
            RandomForestRegressor(n_estimators=250, max_depth=14, min_samples_leaf=2, random_state=42, n_jobs=-1),
        ),
        (
            "GradBoost(lr=0.05,d=3,n=150)",
            GradientBoostingRegressor(n_estimators=150, max_depth=3, learning_rate=0.05, subsample=0.85, random_state=42),
        ),
        (
            "GradBoost(lr=0.05,d=4,n=180)",
            GradientBoostingRegressor(n_estimators=180, max_depth=4, learning_rate=0.05, subsample=0.85, random_state=42),
        ),
    ]
    tuning_log = []
    best_name, best_model, best_rmse = "", None, float("inf")
    for name, model in candidates:
        model.fit(X_train, y_train)
        vp = np.clip(model.predict(X_val), 1.0, 5.0)
        m = regression_metrics(y_val, vp)
        tuning_log.append({"model": name, "val": m})
        print(f"  [VAL TUNE] {name:30s} -> RMSE={m['rmse']:.4f}, MAE={m['mae']:.4f}, Acc@0.5={m['accuracy_within_0_5']:.4f}")
        if m["rmse"] < best_rmse:
            best_rmse = m["rmse"]
            best_name = name
            best_model = model
    print(f"  >>> Selected on VALIDATION only: {best_name} (Val RMSE={best_rmse:.4f})")
    return best_name, best_model, best_model.get_params(), tuning_log


def clone_winner(best_name: str, params: Dict):
    if best_name.startswith("Ridge"):
        return Ridge(**params)
    if best_name.startswith("RandomForest"):
        return RandomForestRegressor(**params)
    return GradientBoostingRegressor(**params)


# ---------------------------------------------------------------------------
# SVD size curve: Train vs Validation RMSE
# ---------------------------------------------------------------------------
def run_svd_size_curve(
    train_inter: pd.DataFrame,
    val_inter: pd.DataFrame,
    global_mean: float,
    sizes: List[int],
) -> Dict:
    """
    1. Internal 1-per-user holdout strictly INSIDE train_inter (for users with >=2 products,
       so every held-out product still exists in the matrix): genuine train vs internal-val
       SVD reconstruction RMSE curve across latent dimensions k.
    2. Main cold-start val split RMSE using SVD(k) + NearestNeighbors(cosine, 10) with
       the stated fallback (honestly documents unseen product_id behavior).
    """
    rng = np.random.default_rng(42)
    counts = train_inter.groupby("user_id")["product_id"].transform("count")
    eligible = train_inter[counts >= 2]
    holdout_idxs = []
    for _, grp in eligible.groupby("user_id"):
        holdout_idxs.append(int(rng.choice(grp.index.to_numpy())))
    holdout_set = set(holdout_idxs)

    int_val = train_inter.loc[sorted(holdout_set)].reset_index(drop=True)
    int_train = train_inter.drop(index=list(holdout_set)).reset_index(drop=True)

    # Mean-center observed ratings inside int_train so SVD captures deviations cleanly
    int_global_mean = float(int_train["rating"].mean())
    int_user_means = int_train.groupby("user_id")["rating"].mean().to_dict()
    int_mat, _, _, iu2i, ip2i, _ = build_user_item_matrix(int_train)
    # Build centered sparse matrix on observed entries only
    coo = int_mat.tocoo()
    centered_data = coo.data - int_global_mean
    centered_mat = csr_matrix((centered_data, (coo.row, coo.col)), shape=int_mat.shape)

    # Main train matrix for cold-start val check
    main_mat, _, _, mu2i, mp2i, m_user_means = build_user_item_matrix(train_inter)
    main_y_val = val_inter["rating"].to_numpy(dtype=float)

    tr_rows, tr_cols, tr_vals = coo.row, coo.col, coo.data
    int_val_pairs = [
        (iu2i.get(u, -1), ip2i.get(p, -1), float(r), u)
        for u, p, r in zip(int_val["user_id"], int_val["product_id"], int_val["rating"])
    ]

    curve = []
    for k in sizes:
        eff_k = min(k, min(centered_mat.shape) - 1)
        svd_int = TruncatedSVD(n_components=eff_k, random_state=42)
        U = svd_int.fit_transform(centered_mat)
        Vt = svd_int.components_

        # Observed-entry Train RMSE (vectorized row dot product)
        tr_pred = np.clip(int_global_mean + np.sum(U[tr_rows] * Vt[:, tr_cols].T, axis=1), 1.0, 5.0)
        tr_rmse = float(np.sqrt(mean_squared_error(tr_vals, tr_pred)))

        # Internal-val RMSE (products exist in matrix!)
        iv_preds = []
        iv_trues = []
        for ui, pi, r, uid in int_val_pairs:
            if ui >= 0 and pi >= 0:
                p = float(np.clip(int_global_mean + np.dot(U[ui], Vt[:, pi]), 1.0, 5.0))
            else:
                p = float(int_user_means.get(uid, int_global_mean))
            iv_preds.append(p)
            iv_trues.append(r)
        iv_rmse = float(np.sqrt(mean_squared_error(iv_trues, iv_preds)))

        # Main cold-start val split RMSE via SVD(k)+NearestNeighbors(cosine,10)
        _, uf, _, nn = fit_svd_nn(main_mat, n_components=eff_k, n_neighbors=10)
        mv_pred, mv_stats = predict_svd_nn(
            val_inter, main_mat, mu2i, mp2i, uf, nn, m_user_means, global_mean
        )
        mv_rmse = float(np.sqrt(mean_squared_error(main_y_val, mv_pred)))

        curve.append(
            {
                "n_components": int(eff_k),
                "internal_train_rmse": round(tr_rmse, 4),
                "internal_val_rmse": round(iv_rmse, 4),
                "cold_start_val_rmse": round(mv_rmse, 4),
                "cold_start_cf_coverage_pct": mv_stats["coverage_pct"],
            }
        )
        print(
            f"  [SVD k={eff_k:3d}] internal_train_RMSE={tr_rmse:.4f}, "
            f"internal_val_RMSE={iv_rmse:.4f}, cold_start_val_RMSE={mv_rmse:.4f}"
        )

    return {
        "internal_train_rows": int(len(int_train)),
        "internal_val_rows": int(len(int_val)),
        "note": (
            "Internal holdout keeps 1 rating per multi-product user inside train_interactions "
            "so products exist in the matrix, revealing true SVD train-vs-val overfitting behavior. "
            "The main 70/15/15 val split isolates product_id, so pure SVD falls back cleanly."
        ),
        "curve": curve,
    }


# ---------------------------------------------------------------------------
# 5-Fold Group CV (grouped by product_id) for Hybrid
# ---------------------------------------------------------------------------
def run_hybrid_group_cv(
    interactions: pd.DataFrame,
    products: pd.DataFrame,
    best_model_name: str,
    best_model_params: Dict,
    n_splits: int = 5,
) -> Dict:
    gkf = GroupKFold(n_splits=n_splits)
    prod_groups = products["product_id"].to_numpy()
    fold_results = []

    print(f"\nRunning {n_splits}-Fold GroupKFold CV (grouped by product_id) for Hybrid (0.6/0.4)...")
    for fold, (tr_pidx, va_pidx) in enumerate(gkf.split(products, groups=prod_groups), start=1):
        tr_prods = products.iloc[tr_pidx].reset_index(drop=True)
        va_prods = products.iloc[va_pidx].reset_index(drop=True)
        tr_pid_set = set(tr_prods["product_id"])
        va_pid_set = set(va_prods["product_id"])
        assert tr_pid_set.isdisjoint(va_pid_set)

        tr_inter = interactions[interactions["product_id"].isin(tr_pid_set)].reset_index(drop=True)
        va_inter = interactions[interactions["product_id"].isin(va_pid_set)].reset_index(drop=True)

        # Fit ALL preprocessing strictly inside fold train
        X_tr, [X_va], arts = fit_product_features(tr_prods, [va_prods], n_svd_text=40)
        y_tr = tr_prods["rating"].to_numpy(dtype=float)

        reg = clone_winner(best_model_name, best_model_params)
        reg.fit(X_tr, y_tr)
        va_pred_map = dict(zip(va_prods["product_id"], np.clip(reg.predict(X_va), 1.0, 5.0)))
        r_model_va = va_inter["product_id"].map(va_pred_map).to_numpy(dtype=float)

        # Similarity component (TF-IDF fit on fold train)
        tfidf = arts["tfidf"]
        tf_tr = tfidf.transform(tr_prods["combined_text"].fillna(""))
        tf_va = tfidf.transform(va_prods["combined_text"].fillna(""))
        global_mean = float(tr_inter["rating"].mean())
        cat_means = tr_inter.groupby("main_category")["rating"].mean().to_dict()
        r_sim_va, _ = predict_tfidf_cosine(
            va_inter, tr_prods, va_prods, tf_tr, tf_va, tr_inter, global_mean, cat_means
        )

        # Hybrid: 0.6 * rating + 0.4 * similarity
        y_va_inter = va_inter["rating"].to_numpy(dtype=float)
        hybrid_va = np.clip(HYBRID_W_RATING * r_model_va + HYBRID_W_SIM * r_sim_va, 1.0, 5.0)

        rm = regression_metrics(y_va_inter, hybrid_va)
        cm = classification_metrics(y_va_inter, hybrid_va, threshold=GOOD_THRESHOLD)
        row = {
            "fold": fold,
            "train_products": int(len(tr_prods)),
            "val_products": int(len(va_prods)),
            "val_interactions": int(len(va_inter)),
            **rm,
            "precision": cm["precision"],
            "recall": cm["recall"],
            "f1": cm["f1"],
            "roc_auc": cm["roc_auc"],
        }
        fold_results.append(row)
        print(
            f"  Fold {fold}: RMSE={rm['rmse']:.4f}, MAE={rm['mae']:.4f}, MSE={rm['mse']:.4f}, "
            f"Acc@0.5={rm['accuracy_within_0_5']:.4f}, F1={cm['f1']:.4f}, AUC={cm['roc_auc']:.4f}"
        )

    metric_keys = ["mae", "rmse", "mse", "accuracy_within_0_5", "precision", "recall", "f1", "roc_auc"]
    summary = {}
    for k in metric_keys:
        vals = [f[k] for f in fold_results if f[k] is not None]
        summary[k] = {
            "mean": round(float(np.mean(vals)), 4),
            "std": round(float(np.std(vals, ddof=1)), 4),
        }

    print(
        f"  >>> 5-Fold CV Mean ± Std: RMSE={summary['rmse']['mean']:.4f} ± {summary['rmse']['std']:.4f}, "
        f"MAE={summary['mae']['mean']:.4f} ± {summary['mae']['std']:.4f}, "
        f"Acc@0.5={summary['accuracy_within_0_5']['mean']:.4f} ± {summary['accuracy_within_0_5']['std']:.4f}"
    )
    return {"n_splits": n_splits, "group_by": "product_id", "folds": fold_results, "summary": summary}


# ---------------------------------------------------------------------------
# Leave-One-Feature-Out (LOFO) Feature Importance on Validation
# ---------------------------------------------------------------------------
def run_lofo_importance(
    train_products: pd.DataFrame,
    val_products: pd.DataFrame,
    val_inter: pd.DataFrame,
    r_sim_val: np.ndarray,
    full_hybrid_val_rmse: float,
    full_hybrid_val_mae: float,
    best_model_name: str,
    best_model_params: Dict,
) -> List[Dict]:
    y_train_prod = train_products["rating"].to_numpy(dtype=float)
    y_val_inter = val_inter["rating"].to_numpy(dtype=float)

    features_to_test = NUMERIC_COLS + ["main_category_ohe", "tfidf_text_svd", "similarity_component_0.4"]
    results = []

    print("\nRunning Leave-One-Feature-Out (LOFO) importance on VALIDATION split...")
    for feat in features_to_test:
        if feat == "similarity_component_0.4":
            # Drop the 0.4 similarity term, keep only rating model
            X_tr, [X_va], _ = fit_product_features(train_products, [val_products], n_svd_text=40)
            reg = clone_winner(best_model_name, best_model_params)
            reg.fit(X_tr, y_train_prod)
            pmap = dict(zip(val_products["product_id"], np.clip(reg.predict(X_va), 1.0, 5.0)))
            pred = val_inter["product_id"].map(pmap).to_numpy(dtype=float)
        else:
            X_tr, [X_va], _ = fit_product_features(
                train_products, [val_products], drop_feature=feat, n_svd_text=40
            )
            reg = clone_winner(best_model_name, best_model_params)
            reg.fit(X_tr, y_train_prod)
            pmap = dict(zip(val_products["product_id"], np.clip(reg.predict(X_va), 1.0, 5.0)))
            r_mod = val_inter["product_id"].map(pmap).to_numpy(dtype=float)
            pred = np.clip(HYBRID_W_RATING * r_mod + HYBRID_W_SIM * r_sim_val, 1.0, 5.0)

        m = regression_metrics(y_val_inter, pred)
        delta_rmse = round(m["rmse"] - full_hybrid_val_rmse, 5)
        delta_mae = round(m["mae"] - full_hybrid_val_mae, 5)
        results.append(
            {
                "removed_feature": feat,
                "val_rmse_without": m["rmse"],
                "val_mae_without": m["mae"],
                "delta_rmse": delta_rmse,
                "delta_mae": delta_mae,
            }
        )
        print(f"  Drop {feat:26s} -> Val RMSE={m['rmse']:.4f} (Δ={delta_rmse:+.5f})")

    results.sort(key=lambda r: r["delta_rmse"], reverse=True)
    return results


# ---------------------------------------------------------------------------
# Main execution
# ---------------------------------------------------------------------------
def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print("AI-ML-081: Full Training & Rigorous Evaluation Suite")
    print("=" * 72)

    products = pd.read_csv(DATA_DIR / "products_catalog.csv")
    interactions = pd.read_csv(DATA_DIR / "user_product_interactions.csv")
    train_products = pd.read_csv(DATA_DIR / "train_products.csv")
    val_products = pd.read_csv(DATA_DIR / "val_products.csv")
    test_products = pd.read_csv(DATA_DIR / "test_products.csv")
    train_inter = pd.read_csv(DATA_DIR / "train_interactions.csv")
    val_inter = pd.read_csv(DATA_DIR / "val_interactions.csv")
    test_inter = pd.read_csv(DATA_DIR / "test_interactions.csv")

    for df in (products, train_products, val_products, test_products, interactions, train_inter, val_inter, test_inter):
        if "combined_text" in df.columns:
            df["combined_text"] = df["combined_text"].fillna("").astype(str)
        if "main_category" in df.columns:
            df["main_category"] = df["main_category"].fillna("Unknown").astype(str)

    y_val_inter = val_inter["rating"].to_numpy(dtype=float)
    y_test_inter = test_inter["rating"].to_numpy(dtype=float)
    global_mean = float(train_inter["rating"].mean())
    cat_means = train_inter.groupby("main_category")["rating"].mean().to_dict()

    # ------------------------------------------------------------------
    # (0) Global-Average Baseline
    # ------------------------------------------------------------------
    base_val = np.full_like(y_val_inter, global_mean)
    base_test = np.full_like(y_test_inter, global_mean)

    # ------------------------------------------------------------------
    # (1) TF-IDF(stop_words="english", ngram_range=(1,2), max_df=0.95, min_df=2) + Cosine
    # ------------------------------------------------------------------
    tfidf = build_tfidf_vectorizer()
    tf_train = tfidf.fit_transform(train_products["combined_text"])
    tf_val = tfidf.transform(val_products["combined_text"])
    tf_test = tfidf.transform(test_products["combined_text"])
    print(f"\n(1) TF-IDF vocab={len(tfidf.vocabulary_)}, matrix={tf_train.shape}")

    tfidf_val_pred, tfidf_val_fb = predict_tfidf_cosine(
        val_inter, train_products, val_products, tf_train, tf_val, train_inter, global_mean, cat_means
    )
    tfidf_test_pred, tfidf_test_fb = predict_tfidf_cosine(
        test_inter, train_products, test_products, tf_train, tf_test, train_inter, global_mean, cat_means
    )
    print(f"    TF-IDF val fallback stats:  {tfidf_val_fb}")
    print(f"    TF-IDF test fallback stats: {tfidf_test_fb}")

    # ------------------------------------------------------------------
    # (2) User-Item Matrix + SVD(50) + NearestNeighbors(cosine, 10)
    # ------------------------------------------------------------------
    ui_mat, ui_users, ui_items, u2i, p2i, user_means = build_user_item_matrix(train_inter)
    cf_svd50, user_factors50, item_factors50, nn10 = fit_svd_nn(ui_mat, n_components=50, n_neighbors=10)
    print(
        f"\n(2) User-Item matrix={ui_mat.shape}, SVD components={cf_svd50.n_components}, "
        f"explained_var={cf_svd50.explained_variance_ratio_.sum():.4f}, NN=(cosine, 10)"
    )
    svd_val_pred, svd_val_fb = predict_svd_nn(
        val_inter, ui_mat, u2i, p2i, user_factors50, nn10, user_means, global_mean
    )
    svd_test_pred, svd_test_fb = predict_svd_nn(
        test_inter, ui_mat, u2i, p2i, user_factors50, nn10, user_means, global_mean
    )
    print(f"    SVD+NN val fallback stats:  {svd_val_fb}")
    print(f"    SVD+NN test fallback stats: {svd_test_fb}")

    # ------------------------------------------------------------------
    # (3) Item-Based Cosine Similarity (user-item matrix columns)
    # ------------------------------------------------------------------
    item_sim_matrix = cosine_similarity(ui_mat.T)
    np.fill_diagonal(item_sim_matrix, 0.0)
    item_val_pred, item_val_fb = predict_item_cosine(
        val_inter, ui_mat, u2i, p2i, item_sim_matrix, user_means, global_mean
    )
    item_test_pred, item_test_fb = predict_item_cosine(
        test_inter, ui_mat, u2i, p2i, item_sim_matrix, user_means, global_mean
    )
    print(f"\n(3) Item-Based Cosine matrix={item_sim_matrix.shape}")
    print(f"    Item-Cosine val fallback stats:  {item_val_fb}")
    print(f"    Item-Cosine test fallback stats: {item_test_fb}")

    # ------------------------------------------------------------------
    # (4) Hybrid Model: 0.6 * rating_model + 0.4 * similarity_rating
    #     Tune rating_model strictly on VALIDATION only!
    # ------------------------------------------------------------------
    print("\n(4) Tuning Hybrid rating component strictly on VALIDATION split...")
    X_tr, [X_va, X_te], feat_arts = fit_product_features(
        train_products, [val_products, test_products], n_svd_text=40
    )
    best_name, best_reg, best_params, tuning_log = tune_rating_model_on_val(
        X_tr,
        train_products["rating"].to_numpy(dtype=float),
        X_va,
        val_products["rating"].to_numpy(dtype=float),
    )

    val_rmod_map = dict(zip(val_products["product_id"], np.clip(best_reg.predict(X_va), 1.0, 5.0)))
    test_rmod_map = dict(zip(test_products["product_id"], np.clip(best_reg.predict(X_te), 1.0, 5.0)))
    r_model_val = val_inter["product_id"].map(val_rmod_map).to_numpy(dtype=float)
    r_model_test = test_inter["product_id"].map(test_rmod_map).to_numpy(dtype=float)

    # Documented weights: 0.6 * rating + 0.4 * similarity
    hybrid_val_pred = np.clip(HYBRID_W_RATING * r_model_val + HYBRID_W_SIM * tfidf_val_pred, 1.0, 5.0)
    hybrid_test_pred = np.clip(HYBRID_W_RATING * r_model_test + HYBRID_W_SIM * tfidf_test_pred, 1.0, 5.0)

    # Validation-only weight sensitivity check (documented weights remain 0.6 / 0.4)
    weight_sensitivity_val = []
    for wr in [0.0, 0.2, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0]:
        ws = round(1.0 - wr, 2)
        vp = np.clip(wr * r_model_val + ws * tfidf_val_pred, 1.0, 5.0)
        weight_sensitivity_val.append({"w_rating": wr, "w_similarity": ws, **regression_metrics(y_val_inter, vp)})

    # ------------------------------------------------------------------
    # Collect Test & Val metrics for all models
    # ------------------------------------------------------------------
    model_preds = {
        "Global Average Baseline": (base_val, base_test),
        "TF-IDF + Cosine": (tfidf_val_pred, tfidf_test_pred),
        "SVD(50) + NearestNeighbors(10)": (svd_val_pred, svd_test_pred),
        "Item-Based Cosine": (item_val_pred, item_test_pred),
        "Hybrid (0.6 Rating + 0.4 Sim)": (hybrid_val_pred, hybrid_test_pred),
    }

    print("\n" + "=" * 72)
    print("FINAL TEST METRICS (untouched test split, n=1,605 interactions, 204 unseen products)")
    print("=" * 72)
    metrics_table = {}
    roc_curves_test = {}
    y_test_bin = (y_test_inter >= GOOD_THRESHOLD).astype(int)

    for name, (vp, tp) in model_preds.items():
        val_reg = regression_metrics(y_val_inter, vp)
        test_reg = regression_metrics(y_test_inter, tp)
        val_clf = classification_metrics(y_val_inter, vp, GOOD_THRESHOLD)
        test_clf = classification_metrics(y_test_inter, tp, GOOD_THRESHOLD)
        fpr, tpr, _ = roc_curve(y_test_bin, tp)
        roc_curves_test[name] = (fpr, tpr, test_clf["roc_auc"])
        metrics_table[name] = {
            "val_regression": val_reg,
            "test_regression": test_reg,
            "val_classification": val_clf,
            "test_classification": test_clf,
        }
        print(
            f"  {name:32s} | MAE={test_reg['mae']:.4f} RMSE={test_reg['rmse']:.4f} "
            f"MSE={test_reg['mse']:.4f} Acc@0.5={test_reg['accuracy_within_0_5']:.4f} | "
            f"P={test_clf['precision']:.4f} R={test_clf['recall']:.4f} "
            f"F1={test_clf['f1']:.4f} AUC={test_clf['roc_auc']:.4f}"
        )

    # Also log standalone rating-model component metrics honestly
    rmod_test_reg = regression_metrics(y_test_inter, r_model_test)
    rmod_test_clf = classification_metrics(y_test_inter, r_model_test, GOOD_THRESHOLD)
    print(
        f"  {'(Ref) ML Rating Component Only':32s} | MAE={rmod_test_reg['mae']:.4f} "
        f"RMSE={rmod_test_reg['rmse']:.4f} MSE={rmod_test_reg['mse']:.4f} "
        f"Acc@0.5={rmod_test_reg['accuracy_within_0_5']:.4f} | F1={rmod_test_clf['f1']:.4f} "
        f"AUC={rmod_test_clf['roc_auc']:.4f}"
    )

    # ------------------------------------------------------------------
    # SVD Train vs Validation RMSE curve across sizes
    # ------------------------------------------------------------------
    print("\nComputing Train vs Validation RMSE across SVD sizes...")
    svd_curve = run_svd_size_curve(
        train_inter,
        val_inter,
        global_mean,
        sizes=[5, 10, 15, 20, 30, 40, 50, 75, 100, 120, 150],
    )

    # ------------------------------------------------------------------
    # 5-Fold GroupKFold CV for Hybrid (grouped by product_id)
    # ------------------------------------------------------------------
    cv_results = run_hybrid_group_cv(interactions, products, best_name, best_params, n_splits=5)

    # ------------------------------------------------------------------
    # Leave-One-Feature-Out (LOFO) Feature Importance on Validation
    # ------------------------------------------------------------------
    hyb_val_m = metrics_table["Hybrid (0.6 Rating + 0.4 Sim)"]["val_regression"]
    lofo_results = run_lofo_importance(
        train_products,
        val_products,
        val_inter,
        tfidf_val_pred,
        hyb_val_m["rmse"],
        hyb_val_m["mae"],
        best_name,
        best_params,
    )

    # ------------------------------------------------------------------
    # Save artifacts & JSON report
    # ------------------------------------------------------------------
    joblib.dump(
        {
            "tfidf": tfidf,
            "tfidf_train": tf_train,
            "ui_mat": ui_mat,
            "ui_users": ui_users,
            "ui_items": ui_items,
            "u2i": u2i,
            "p2i": p2i,
            "cf_svd50": cf_svd50,
            "user_factors50": user_factors50,
            "item_factors50": item_factors50,
            "nn10": nn10,
            "item_sim_matrix": item_sim_matrix,
            "hybrid_rating_model_name": best_name,
            "hybrid_rating_model": best_reg,
            "hybrid_feature_artifacts": feat_arts,
            "hybrid_weights": {"rating": HYBRID_W_RATING, "similarity": HYBRID_W_SIM},
            "global_train_mean": global_mean,
            "train_category_means": cat_means,
            "train_user_means": user_means,
        },
        MODELS_DIR / "suite_artifacts.joblib",
    )

    suite_metrics = {
        "project": "Personalized Product Recommendation System (AI-ML-081)",
        "hybrid_formula": "0.6 * rating_model + 0.4 * tfidf_similarity_rating",
        "hybrid_weights": {"rating": HYBRID_W_RATING, "similarity": HYBRID_W_SIM},
        "selected_rating_component_val_only": best_name,
        "good_rating_threshold": GOOD_THRESHOLD,
        "global_train_mean_rating": round(global_mean, 4),
        "fallback_policy": {
            "tfidf_cosine": "Unseen user_id or zero positive cosine similarity -> train main_category mean rating, else global train mean rating.",
            "svd50_nn10": "Unseen product_id or no neighbor rated product -> user train mean rating (if returning user), else global train mean rating.",
            "item_based_cosine": "Unseen product_id or no positively correlated co-rated items -> user train mean rating (if returning user), else global train mean rating.",
            "hybrid": "ML rating component predicts unseen products directly (weight 0.6) + TF-IDF cosine similarity-weighted rating with fallback (weight 0.4).",
        },
        "fallback_coverage": {
            "tfidf_val": tfidf_val_fb,
            "tfidf_test": tfidf_test_fb,
            "svd50_nn10_val": svd_val_fb,
            "svd50_nn10_test": svd_test_fb,
            "item_cosine_val": item_val_fb,
            "item_cosine_test": item_test_fb,
        },
        "tfidf_config": {
            "stop_words": "english",
            "ngram_range": [1, 2],
            "max_df": 0.95,
            "min_df": 2,
            "vocab_size_fit_on_train": int(len(tfidf.vocabulary_)),
        },
        "svd_nn_config": {
            "matrix_shape": [int(ui_mat.shape[0]), int(ui_mat.shape[1])],
            "n_components": int(cf_svd50.n_components),
            "explained_variance_ratio_sum": round(float(cf_svd50.explained_variance_ratio_.sum()), 4),
            "nn_metric": "cosine",
            "nn_neighbors": 10,
        },
        "validation_tuning_log": tuning_log,
        "weight_sensitivity_val_only": weight_sensitivity_val,
        "models": metrics_table,
        "rating_component_only_test": {
            "regression": rmod_test_reg,
            "classification": rmod_test_clf,
        },
        "hybrid_5fold_group_cv": cv_results,
        "svd_size_curve": svd_curve,
        "lofo_feature_importance_val": lofo_results,
    }
    with open(OUTPUTS_DIR / "suite_metrics.json", "w", encoding="utf-8") as f:
        json.dump(suite_metrics, f, indent=2)

    # ------------------------------------------------------------------
    # Charts 15–19
    # ------------------------------------------------------------------
    # Chart 15: Model Comparison on TEST (MAE, RMSE, MSE, Acc@0.5)
    names_short = [
        "Global\nBaseline",
        "TF-IDF +\nCosine",
        "SVD(50) +\nNN(10)",
        "Item-Based\nCosine",
        "Hybrid\n(0.6R+0.4S)",
    ]
    full_keys = list(model_preds.keys())
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.8))
    specs = [
        ("mae", "Test MAE (Lower is Better)", COLORS["primary"]),
        ("rmse", "Test RMSE (Lower is Better)", COLORS["danger"]),
        ("mse", "Test MSE (Lower is Better)", COLORS["purple"]),
        ("accuracy_within_0_5", "Test Accuracy Within ±0.5 Stars (Higher is Better)", COLORS["success"]),
    ]
    for ax, (metric, title, color) in zip(axes.ravel(), specs):
        vals = [metrics_table[k]["test_regression"][metric] for k in full_keys]
        bar_colors = [color if i < 4 else COLORS["accent"] for i in range(5)]
        bars = ax.bar(names_short, vals, color=bar_colors, width=0.58)
        ax.set_title(title)
        ax.set_ylim(0, max(vals) * 1.24)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + max(vals) * 0.02, f"{v:.4f}", ha="center", fontsize=8.5, fontweight="bold")
    fig.suptitle("AI-ML-081 • Test Split Model Comparison (n=1,605 interactions, 204 unseen products)", fontsize=14, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(OUTPUTS_DIR / "15_model_comparison_metrics.png", dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # Chart 16: ROC Curves & Hybrid Confusion Matrix (good = rating >= 4.0)
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.4))
    palette = [COLORS["slate"], COLORS["secondary"], COLORS["purple"], COLORS["accent"], COLORS["primary"]]
    for (name, (fpr, tpr, auc)), col in zip(roc_curves_test.items(), palette):
        lw = 2.6 if "Hybrid" in name else 1.7
        ls = "--" if "Baseline" in name else "-"
        axes[0].plot(fpr, tpr, color=col, linewidth=lw, linestyle=ls, label=f"{name} (AUC={auc:.3f})")
    axes[0].plot([0, 1], [0, 1], color="#94A3B8", linestyle=":", linewidth=1.2)
    axes[0].set_title("ROC Curves on Test Split (good = rating ≥ 4.0)")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].legend(loc="lower right", fontsize=8.3, frameon=True, facecolor="white")

    cm = np.array(metrics_table["Hybrid (0.6 Rating + 0.4 Sim)"]["test_classification"]["confusion_matrix"])
    im = axes[1].imshow(cm, cmap="Blues")
    axes[1].set_xticks([0, 1])
    axes[1].set_yticks([0, 1])
    axes[1].set_xticklabels(["Pred < 4.0", "Pred ≥ 4.0"])
    axes[1].set_yticklabels(["Actual < 4.0", "Actual ≥ 4.0"])
    axes[1].set_title(
        "Hybrid Confusion Matrix (Test Split)\n"
        f"P={metrics_table['Hybrid (0.6 Rating + 0.4 Sim)']['test_classification']['precision']:.3f}, "
        f"R={metrics_table['Hybrid (0.6 Rating + 0.4 Sim)']['test_classification']['recall']:.3f}, "
        f"F1={metrics_table['Hybrid (0.6 Rating + 0.4 Sim)']['test_classification']['f1']:.3f}"
    )
    axes[1].grid(False)
    labels = [["TN", "FP"], ["FN", "TP"]]
    thresh = cm.max() / 2.0
    for r in range(2):
        for c in range(2):
            axes[1].text(
                c,
                r,
                f"{labels[r][c]}\n{cm[r, c]:,}",
                ha="center",
                va="center",
                fontsize=12,
                fontweight="bold",
                color="white" if cm[r, c] > thresh else COLORS["slate"],
            )
    plt.colorbar(im, ax=axes[1], shrink=0.82)
    fig.suptitle("AI-ML-081 • Classification Diagnostics (Test Split, good = rating ≥ 4.0)", fontsize=14, fontweight="bold", y=1.03)
    fig.savefig(OUTPUTS_DIR / "16_classification_roc_confusion.png", dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # Chart 17: Train vs Validation RMSE across SVD sizes
    ks = [c["n_components"] for c in svd_curve["curve"]]
    int_tr = [c["internal_train_rmse"] for c in svd_curve["curve"]]
    int_va = [c["internal_val_rmse"] for c in svd_curve["curve"]]
    cs_va = [c["cold_start_val_rmse"] for c in svd_curve["curve"]]

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))
    axes[0].plot(ks, int_tr, marker="o", color=COLORS["primary"], linewidth=2.2, label="Train RMSE (observed entries)")
    axes[0].plot(ks, int_va, marker="s", color=COLORS["danger"], linewidth=2.2, label="Internal-Val RMSE (warm products)")
    axes[0].axvline(50, color=COLORS["accent"], linestyle="--", linewidth=1.6, label="SVD(50) Selected")
    axes[0].set_title("Internal Holdout Inside Train\n(True SVD Bias-Variance Curve)")
    axes[0].set_xlabel("SVD n_components")
    axes[0].set_ylabel("RMSE")
    axes[0].legend(frameon=True, facecolor="white", fontsize=8.8)

    axes[1].plot(ks, cs_va, marker="D", color=COLORS["purple"], linewidth=2.2, label="Cold-Start Val RMSE (fallback)")
    axes[1].axhline(
        metrics_table["Global Average Baseline"]["val_regression"]["rmse"],
        color=COLORS["slate"],
        linestyle="--",
        linewidth=1.5,
        label="Global-Average Baseline Val RMSE",
    )
    axes[1].axvline(50, color=COLORS["accent"], linestyle="--", linewidth=1.6, label="SVD(50)")
    axes[1].set_title("Main 70/15/15 Val Split (Unseen product_ids)\n(0% CF Overlap → Stated Fallback)")
    axes[1].set_xlabel("SVD n_components")
    axes[1].set_ylabel("RMSE")
    axes[1].legend(frameon=True, facecolor="white", fontsize=8.6)
    fig.suptitle("AI-ML-081 • Train vs Validation RMSE Across SVD Sizes", fontsize=14, fontweight="bold", y=1.03)
    fig.savefig(OUTPUTS_DIR / "17_svd_train_vs_val_rmse.png", dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # Chart 18: Leave-One-Feature-Out (LOFO) Feature Importance on Validation
    lofo_plot = list(reversed(lofo_results))
    f_labels = [r["removed_feature"] for r in lofo_plot]
    d_rmse = [r["delta_rmse"] for r in lofo_plot]
    bar_cols = [COLORS["danger"] if v > 0 else COLORS["secondary"] for v in d_rmse]

    fig, ax = plt.subplots(figsize=(10.5, 6.4))
    bars = ax.barh(f_labels, d_rmse, color=bar_cols, height=0.66)
    ax.axvline(0, color=COLORS["slate"], linewidth=1.2)
    ax.set_xlabel("Δ Validation RMSE When Feature Is Removed (+ = Important, − = Slight Noise)")
    ax.set_title(
        f"Leave-One-Feature-Out (LOFO) Importance on Validation\n"
        f"(Full Hybrid Val RMSE = {hyb_val_m['rmse']:.4f})"
    )
    pad = max(abs(min(d_rmse)), abs(max(d_rmse)), 1e-4) * 0.04
    ax.set_xlim(min(d_rmse) - pad * 5, max(d_rmse) + pad * 5)
    for b, v in zip(bars, d_rmse):
        ha = "left" if v >= 0 else "right"
        offset = pad * 0.6 if v >= 0 else -pad * 0.6
        ax.text(v + offset, b.get_y() + b.get_height() / 2, f"{v:+.5f}", va="center", ha=ha, fontsize=8.3)
    fig.savefig(OUTPUTS_DIR / "18_lofo_feature_importance.png", dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # Chart 19: 5-Fold Group CV Results for Hybrid
    folds = [f"Fold {r['fold']}" for r in cv_results["folds"]]
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.0))
    x = np.arange(len(folds))
    w = 0.27
    axes[0].bar(x - w, [r["rmse"] for r in cv_results["folds"]], w, label="RMSE", color=COLORS["danger"])
    axes[0].bar(x, [r["mae"] for r in cv_results["folds"]], w, label="MAE", color=COLORS["primary"])
    axes[0].bar(x + w, [r["mse"] for r in cv_results["folds"]], w, label="MSE", color=COLORS["purple"])
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(folds)
    axes[0].set_ylabel("Error")
    axes[0].set_title(
        f"5-Fold GroupKFold CV Error Metrics\n"
        f"RMSE: {cv_results['summary']['rmse']['mean']:.4f} ± {cv_results['summary']['rmse']['std']:.4f}"
    )
    axes[0].legend(frameon=True, facecolor="white")

    axes[1].bar(x - w / 2, [r["accuracy_within_0_5"] for r in cv_results["folds"]], w, label="Acc ±0.5", color=COLORS["success"])
    axes[1].bar(x + w / 2, [r["f1"] for r in cv_results["folds"]], w, label="F1 (≥4.0)", color=COLORS["accent"])
    axes[1].plot(x, [r["roc_auc"] for r in cv_results["folds"]], marker="o", color=COLORS["slate"], linewidth=2, label="ROC-AUC")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(folds)
    axes[1].set_ylim(0.5, 1.05)
    axes[1].set_ylabel("Score")
    axes[1].set_title(
        f"5-Fold GroupKFold CV Accuracy & Classification\n"
        f"Acc@0.5: {cv_results['summary']['accuracy_within_0_5']['mean']:.4f} ± {cv_results['summary']['accuracy_within_0_5']['std']:.4f}"
    )
    axes[1].legend(frameon=True, facecolor="white", loc="lower right")
    fig.suptitle("AI-ML-081 • Hybrid (0.6 Rating + 0.4 Sim) 5-Fold Group CV by product_id", fontsize=14, fontweight="bold", y=1.03)
    fig.savefig(OUTPUTS_DIR / "19_hybrid_5fold_group_cv.png", dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    print("\nSaved suite_artifacts.joblib, suite_metrics.json, and charts 15–19.")


if __name__ == "__main__":
    main()
