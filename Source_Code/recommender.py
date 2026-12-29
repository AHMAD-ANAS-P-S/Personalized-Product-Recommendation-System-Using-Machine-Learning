"""
Reusable cached recommendation engine backed by trained artifacts in
Source_Code/models/ (including suite_artifacts.joblib from train_suite.py).

Every recommendation item includes:
  - product_id, product_name, main_category, leaf_category
  - predicted_rating (1.0 - 5.0)
  - similarity (0.0 - 1.0)
  - score / hybrid_score (0.0 - 1.0 or weighted rating)
  - fallback_used (honest cold-start disclosure)
"""

from __future__ import annotations

import json
import threading
from collections import OrderedDict
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
OUTPUTS_DIR = BASE_DIR / "outputs"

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


def _minmax(arr: np.ndarray) -> np.ndarray:
    lo, hi = float(np.min(arr)), float(np.max(arr))
    if hi - lo < 1e-12:
        return np.zeros_like(arr, dtype=float)
    return (arr - lo) / (hi - lo)


class SimpleLRUCache:
    """Thread-safe bounded LRU cache with real hit/miss counters."""

    def __init__(self, maxsize: int = 256) -> None:
        self.maxsize = maxsize
        self._data: OrderedDict[Tuple, Any] = OrderedDict()
        self._lock = threading.Lock()
        self.hits = 0
        self.misses = 0

    def get_or_compute(self, key: Tuple, fn: Callable[[], Any]) -> Tuple[Any, bool]:
        with self._lock:
            if key in self._data:
                self._data.move_to_end(key)
                self.hits += 1
                return self._data[key], True
        val = fn()
        with self._lock:
            self._data[key] = val
            self._data.move_to_end(key)
            if len(self._data) > self.maxsize:
                self._data.popitem(last=False)
            self.misses += 1
        return val, False

    def stats(self) -> Dict[str, Any]:
        with self._lock:
            total = self.hits + self.misses
            hit_rate = round(100.0 * self.hits / total, 2) if total > 0 else 0.0
            return {
                "size": len(self._data),
                "maxsize": self.maxsize,
                "hits": self.hits,
                "misses": self.misses,
                "hit_rate_pct": hit_rate,
            }

    def clear(self) -> None:
        with self._lock:
            self._data.clear()
            self.hits = 0
            self.misses = 0


class ProductRecommender:
    def __init__(self) -> None:
        self.products = pd.read_csv(DATA_DIR / "products_catalog.csv")
        self.interactions = pd.read_csv(DATA_DIR / "user_product_interactions.csv")

        for col in ("product_name", "about_product", "img_link", "product_link", "combined_text"):
            self.products[col] = self.products[col].fillna("").astype(str)
        self.products["main_category"] = self.products["main_category"].fillna("Unknown").astype(str)
        self.products["main_category_readable"] = self.products["main_category_readable"].fillna("Other").astype(str)
        self.products["leaf_category_readable"] = self.products["leaf_category_readable"].fillna("Other").astype(str)

        # Load suite artifacts (preferred, matches train_suite.py 100%)
        self.suite = joblib.load(MODELS_DIR / "suite_artifacts.joblib")
        self.tfidf = self.suite["tfidf"]
        self.tfidf_catalog = self.tfidf.transform(self.products["combined_text"])
        self.global_mean = float(self.suite["global_train_mean"])
        self.cat_means: Dict[str, float] = self.suite["train_category_means"]
        self.user_means: Dict[str, float] = self.suite["train_user_means"]
        self.u2i: Dict[str, int] = self.suite["u2i"]
        self.p2i: Dict[str, int] = self.suite["p2i"]
        self.user_factors50: np.ndarray = self.suite["user_factors50"]
        self.item_factors50: np.ndarray = self.suite["item_factors50"]
        self.nn10 = self.suite["nn10"]
        self.item_sim_matrix: np.ndarray = self.suite["item_sim_matrix"]
        self.ui_mat_csc = self.suite["ui_mat"].tocsc()

        # Precompute ML predicted ratings for the entire catalog using train-fit artifacts
        feat_arts = self.suite["hybrid_feature_artifacts"]
        parts = []
        if feat_arts.get("num_cols"):
            parts.append(feat_arts["scaler"].transform(self.products[feat_arts["num_cols"]].to_numpy(dtype=float)))
        if feat_arts.get("use_cat"):
            parts.append(feat_arts["ohe"].transform(self.products[["main_category"]]))
        if feat_arts.get("use_text"):
            parts.append(feat_arts["svd_text"].transform(self.tfidf_catalog))
        X_catalog = np.hstack(parts)
        self.products["predicted_rating"] = np.clip(
            self.suite["hybrid_rating_model"].predict(X_catalog), 1.0, 5.0
        )

        # Bayesian popularity score
        cat_scores = joblib.load(MODELS_DIR / "catalog_scores.joblib")
        self.products["bayesian_score"] = cat_scores["catalog_bayesian"]

        # Lookup structures
        self.pid_to_idx: Dict[str, int] = {
            pid: i for i, pid in enumerate(self.products["product_id"].tolist())
        }
        self.user_history: Dict[str, List[str]] = (
            self.interactions.groupby("user_id")["product_id"].apply(list).to_dict()
        )
        self.user_names: Dict[str, str] = (
            self.interactions[self.interactions["user_name"].fillna("").str.len() > 0]
            .groupby("user_id")["user_name"]
            .first()
            .to_dict()
        )

        # Real sample user_ids (top active + mix of splits)
        uc = self.interactions.groupby("user_id")["product_id"].nunique().sort_values(ascending=False)
        self.sample_users = [
            {
                "user_id": uid,
                "user_name": self.user_names.get(uid, "Amazon Reviewer"),
                "review_count": int(cnt),
                "in_train_cf": uid in self.u2i,
            }
            for uid, cnt in uc.head(16).items()
        ]

        # Real sample product_ids (diverse main categories, popular + in-train & cold-start test!)
        sample_prods: List[Dict[str, Any]] = []
        seen_pids = set()
        for cat, grp in self.products.sort_values("rating_count", ascending=False).groupby("main_category_readable"):
            row = grp.iloc[0]
            pid = str(row["product_id"])
            if pid not in seen_pids:
                seen_pids.add(pid)
                sample_prods.append(
                    {
                        "product_id": pid,
                        "product_name": str(row["product_name"])[:62],
                        "category": str(cat),
                        "split": str(row["split"]),
                        "rating": round(float(row["rating"]), 2),
                    }
                )
        # Ensure we also include 2 test-split cold-start products explicitly
        test_top = (
            self.products[self.products["split"] == "test"]
            .sort_values("rating_count", ascending=False)
            .head(2)
        )
        for _, row in test_top.iterrows():
            pid = str(row["product_id"])
            if pid not in seen_pids:
                seen_pids.add(pid)
                sample_prods.append(
                    {
                        "product_id": pid,
                        "product_name": str(row["product_name"])[:62],
                        "category": str(row["main_category_readable"]),
                        "split": "test",
                        "rating": round(float(row["rating"]), 2),
                    }
                )
        self.sample_products = sample_prods[:14]

        self.main_categories = sorted(self.products["main_category_readable"].unique().tolist())

        # Load JSON reports
        self.preprocessing_report = self._load_json(OUTPUTS_DIR / "preprocessing_report.json")
        self.eda_summary = self._load_json(OUTPUTS_DIR / "eda_summary.json")
        self.metrics = self._load_json(OUTPUTS_DIR / "metrics.json")
        self.suite_metrics = self._load_json(OUTPUTS_DIR / "suite_metrics.json")

        # Real LRU cache
        self.cache = SimpleLRUCache(maxsize=256)

    @staticmethod
    def _load_json(path: Path) -> Dict:
        if path.exists():
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        return {}

    def _serialize(
        self,
        idx: int,
        predicted_rating: Optional[float] = None,
        similarity: Optional[float] = None,
        score: Optional[float] = None,
        reason: str = "",
        fallback_used: bool = False,
    ) -> Dict[str, Any]:
        row = self.products.iloc[idx]
        pred_r = float(row["predicted_rating"]) if predicted_rating is None else float(predicted_rating)
        sim_v = 0.0 if similarity is None else float(similarity)
        return {
            "product_id": str(row["product_id"]),
            "product_name": str(row["product_name"]),
            "category": str(row["main_category_readable"]),
            "main_category": str(row["main_category_readable"]),
            "leaf_category": str(row["leaf_category_readable"]),
            "predicted_rating": round(float(np.clip(pred_r, 1.0, 5.0)), 2),
            "similarity": round(float(np.clip(sim_v, 0.0, 1.0)), 4),
            "score": round(float(score if score is not None else pred_r), 4),
            "actual_rating": round(float(row["rating"]), 2),
            "rating": round(float(row["rating"]), 2),
            "rating_count": int(row["rating_count"]),
            "discounted_price": round(float(row["discounted_price"]), 2),
            "actual_price": round(float(row["actual_price"]), 2),
            "price_difference": round(float(row["price_difference"]), 2),
            "discount_percentage": round(float(row["discount_percentage"]), 1),
            "discount_ratio": round(float(row["discount_ratio"]), 3),
            "bayesian_score": round(float(row["bayesian_score"]), 3),
            "img_link": str(row["img_link"]),
            "product_link": str(row["product_link"]),
            "split": str(row["split"]),
            "in_train_cf": str(row["product_id"]) in self.p2i,
            "reason": reason,
            "fallback_used": fallback_used,
        }

    def get_user_history(self, user_id: str) -> List[Dict[str, Any]]:
        pids = self.user_history.get(user_id, [])
        return [
            self._serialize(self.pid_to_idx[p], similarity=1.0, reason="Reviewed by user")
            for p in pids
            if p in self.pid_to_idx
        ]

    # ------------------------------------------------------------------
    # Top 10 for user_id (cached)
    # ------------------------------------------------------------------
    def recommend_for_user(
        self,
        user_id: str,
        top_n: int = 10,
        method: str = "hybrid",
        category: str = "All",
        max_price: Optional[float] = None,
    ) -> Dict[str, Any]:
        key = ("user", user_id.strip(), int(top_n), method.lower(), category, max_price)

        def _compute() -> Dict[str, Any]:
            return self._compute_user_recs(user_id.strip(), top_n, method.lower(), category, max_price)

        data, cache_hit = self.cache.get_or_compute(key, _compute)
        out = dict(data)
        out["cache_hit"] = cache_hit
        return out

    def _compute_user_recs(
        self,
        user_id: str,
        top_n: int,
        method: str,
        category: str,
        max_price: Optional[float],
    ) -> Dict[str, Any]:
        n = len(self.products)
        hist_pids = self.user_history.get(user_id, [])
        hist_set = set(hist_pids)
        hist_idxs = [self.pid_to_idx[p] for p in hist_pids if p in self.pid_to_idx]
        ml_pred = self.products["predicted_rating"].to_numpy(dtype=float)
        bay_score = self.products["bayesian_score"].to_numpy(dtype=float)

        # Fallback for unseen user_id
        if not hist_idxs:
            mask = np.ones(n, dtype=bool)
            if category and category != "All":
                mask &= (self.products["main_category_readable"] == category).to_numpy()
            if max_price is not None and max_price > 0:
                mask &= (self.products["discounted_price"] <= max_price).to_numpy()
            cands = np.where(mask)[0]
            order = cands[np.argsort(-bay_score[cands])[:top_n]]
            recs = [
                self._serialize(
                    int(i),
                    predicted_rating=float(ml_pred[i]),
                    similarity=0.0,
                    score=float(bay_score[i]),
                    reason="Fallback: popular + ML rating (unseen user_id)",
                    fallback_used=True,
                )
                for i in order
            ]
            return {
                "user_id": user_id,
                "user_name": self.user_names.get(user_id, "New / Unseen User"),
                "method": method,
                "in_train_cf": False,
                "fallback_notice": f"user_id '{user_id}' has no review history — showing ML-rated popular fallback.",
                "history": [],
                "recommendations": recs,
            }

        # Content TF-IDF similarity against user's reviewed items
        user_vec = np.asarray(self.tfidf_catalog[hist_idxs].mean(axis=0))
        tfidf_sim = np.clip(cosine_similarity(user_vec, self.tfidf_catalog).ravel(), 0.0, 1.0)

        # Optional SVD(50) + NearestNeighbors(cosine, 10) rating predictions for train-catalog items
        cf_available = user_id in self.u2i
        cf_pred = np.full(n, np.nan, dtype=float)
        if cf_available:
            ui = self.u2i[user_id]
            dists, nbrs = self.nn10.kneighbors(self.user_factors50[ui : ui + 1])
            nbrs = nbrs[0]
            sims_nn = np.clip(1.0 - dists[0], 0.0, 1.0)
            valid = (nbrs != ui) & (sims_nn > 0)
            nbrs, sims_nn = nbrs[valid], sims_nn[valid]
            if len(nbrs) > 0:
                sub = self.ui_mat_csc[nbrs, :].toarray()  # (k, n_train_items)
                w_mat = sims_nn[:, None] * (sub > 0)
                w_sum = w_mat.sum(axis=0)
                num = (w_mat * sub).sum(axis=0)
                for pid, col in self.p2i.items():
                    if pid in self.pid_to_idx and w_sum[col] > 0:
                        cf_pred[self.pid_to_idx[pid]] = float(num[col] / w_sum[col])

        # Build ranking score & displayed predicted rating per method
        if method == "tfidf":
            pred_arr = ml_pred
            sim_arr = tfidf_sim
            rank_score = tfidf_sim
            reason = "TF-IDF cosine similarity to your review history"
            fb_flag = False
        elif method == "svd":
            pred_arr = np.where(~np.isnan(cf_pred), cf_pred, ml_pred)
            sim_arr = tfidf_sim
            rank_score = np.where(~np.isnan(cf_pred), 0.7 * _minmax(np.nan_to_num(cf_pred)) + 0.3 * tfidf_sim, 0.5 * _minmax(ml_pred) + 0.5 * tfidf_sim)
            reason = "SVD(50) + NearestNeighbors(cosine, 10)" if cf_available else "Fallback: user not in train CF matrix"
            fb_flag = not cf_available
        else:
            # Hybrid: documented 0.6 * rating + 0.4 * similarity
            pred_arr = np.where(~np.isnan(cf_pred), 0.5 * ml_pred + 0.5 * cf_pred, ml_pred)
            sim_arr = tfidf_sim
            rating_norm = (np.clip(pred_arr, 1.0, 5.0) - 1.0) / 4.0
            rank_score = 0.6 * rating_norm + 0.4 * sim_arr
            reason = "Hybrid: 0.6 × rating + 0.4 × similarity"
            fb_flag = not cf_available

        mask = ~self.products["product_id"].isin(hist_set).to_numpy()
        if category and category != "All":
            mask &= (self.products["main_category_readable"] == category).to_numpy()
        if max_price is not None and max_price > 0:
            mask &= (self.products["discounted_price"] <= max_price).to_numpy()

        cands = np.where(mask)[0]
        top_idxs = cands[np.argsort(-rank_score[cands])[:top_n]] if len(cands) else np.array([], dtype=int)

        recs = [
            self._serialize(
                int(i),
                predicted_rating=float(pred_arr[i]),
                similarity=float(sim_arr[i]),
                score=float(rank_score[i]),
                reason=reason if (method != "svd" or not np.isnan(cf_pred[i])) else "Cold-start fallback: ML rating + TF-IDF sim",
                fallback_used=bool(fb_flag or (method == "svd" and np.isnan(cf_pred[i]))),
            )
            for i in top_idxs
        ]

        return {
            "user_id": user_id,
            "user_name": self.user_names.get(user_id, "Amazon Reviewer"),
            "method": method,
            "in_train_cf": cf_available,
            "fallback_notice": "" if cf_available else "User is outside train CF matrix; content + ML rating fallback active.",
            "history": self.get_user_history(user_id),
            "recommendations": recs,
        }

    # ------------------------------------------------------------------
    # Top 10 similar products for product_id (cached)
    # ------------------------------------------------------------------
    def recommend_similar_products(
        self, product_id: str, top_n: int = 10, mode: str = "hybrid"
    ) -> Dict[str, Any]:
        key = ("product", product_id.strip(), int(top_n), mode.lower())
        data, cache_hit = self.cache.get_or_compute(
            key, lambda: self._compute_similar(product_id.strip(), top_n, mode.lower())
        )
        out = dict(data)
        out["cache_hit"] = cache_hit
        return out

    def _compute_similar(self, product_id: str, top_n: int, mode: str) -> Dict[str, Any]:
        if product_id not in self.pid_to_idx:
            return {"error": f"Product ID '{product_id}' not found in catalog.", "anchor": None, "similar": []}

        idx = self.pid_to_idx[product_id]
        n = len(self.products)
        ml_pred = self.products["predicted_rating"].to_numpy(dtype=float)

        # Always compute exact TF-IDF cosine similarity for transparency
        tfidf_sim = np.clip(cosine_similarity(self.tfidf_catalog[idx], self.tfidf_catalog).ravel(), 0.0, 1.0)
        fallback_used = False
        fallback_notice = ""

        if mode in ("tfidf", "content"):
            sim_vec = tfidf_sim
            rank_score = sim_vec
            reason = "TF-IDF (1,2)-gram cosine similarity"
        elif mode == "item_cosine":
            sim_vec = np.zeros(n, dtype=float)
            if product_id in self.p2i:
                col = self.p2i[product_id]
                raw = self.item_sim_matrix[col]
                for pid, j in self.p2i.items():
                    if pid in self.pid_to_idx:
                        sim_vec[self.pid_to_idx[pid]] = max(0.0, float(raw[j]))
                if np.max(sim_vec) == 0.0:
                    sim_vec = tfidf_sim
                    fallback_used = True
                    fallback_notice = "No co-review overlap in train matrix; fell back to TF-IDF cosine similarity."
                    reason = "Fallback: TF-IDF cosine similarity"
                else:
                    reason = "Item-based collaborative cosine similarity"
            else:
                sim_vec = tfidf_sim
                fallback_used = True
                fallback_notice = "Unseen product_id (val/test split, not in train CF matrix); fell back to TF-IDF cosine similarity."
                reason = "Cold-start fallback: TF-IDF cosine similarity"
            rank_score = sim_vec
        elif mode == "svd":
            sim_vec = np.zeros(n, dtype=float)
            if product_id in self.p2i:
                col = self.p2i[product_id]
                v = self.item_factors50[col : col + 1]
                raw = cosine_similarity(v, self.item_factors50).ravel()
                for pid, j in self.p2i.items():
                    if pid in self.pid_to_idx:
                        sim_vec[self.pid_to_idx[pid]] = max(0.0, float(raw[j]))
                reason = "SVD(50) latent item cosine similarity"
            else:
                sim_vec = tfidf_sim
                fallback_used = True
                fallback_notice = "Unseen product_id (val/test split, not in train SVD matrix); fell back to TF-IDF cosine similarity."
                reason = "Cold-start fallback: TF-IDF cosine similarity"
            rank_score = sim_vec
        else:
            # Hybrid: 0.6 * rating + 0.4 * similarity
            sim_vec = tfidf_sim
            rating_norm = (np.clip(ml_pred, 1.0, 5.0) - 1.0) / 4.0
            rank_score = 0.6 * rating_norm + 0.4 * sim_vec
            reason = "Hybrid: 0.6 × rating + 0.4 × similarity"

        rank_copy = rank_score.copy()
        rank_copy[idx] = -1e9
        top_idxs = np.argsort(-rank_copy)[:top_n]

        anchor = self._serialize(idx, predicted_rating=float(ml_pred[idx]), similarity=1.0, reason="Anchor product")
        similar = [
            self._serialize(
                int(i),
                predicted_rating=float(ml_pred[i]),
                similarity=float(sim_vec[i]),
                score=float(rank_score[i]),
                reason=reason,
                fallback_used=fallback_used,
            )
            for i in top_idxs
        ]
        return {
            "anchor": anchor,
            "mode": mode,
            "fallback_used": fallback_used,
            "fallback_notice": fallback_notice,
            "similar": similar,
        }

    # ------------------------------------------------------------------
    # Dedicated Hybrid Endpoint: w_rating * rating + w_sim * similarity
    # ------------------------------------------------------------------
    def recommend_hybrid(
        self,
        user_id: str = "",
        product_id: str = "",
        w_rating: float = 0.6,
        w_sim: float = 0.4,
        top_n: int = 10,
        category: str = "All",
    ) -> Dict[str, Any]:
        # Normalize weights safely so they sum to 1.0
        total_w = max(1e-9, float(w_rating) + float(w_sim))
        wr = round(float(w_rating) / total_w, 4)
        ws = round(float(w_sim) / total_w, 4)
        key = ("hybrid", user_id.strip(), product_id.strip(), wr, ws, int(top_n), category)

        data, cache_hit = self.cache.get_or_compute(
            key, lambda: self._compute_hybrid(user_id.strip(), product_id.strip(), wr, ws, top_n, category)
        )
        out = dict(data)
        out["cache_hit"] = cache_hit
        return out

    def _compute_hybrid(
        self,
        user_id: str,
        product_id: str,
        wr: float,
        ws: float,
        top_n: int,
        category: str,
    ) -> Dict[str, Any]:
        n = len(self.products)
        ml_pred = self.products["predicted_rating"].to_numpy(dtype=float)
        rating_norm = (np.clip(ml_pred, 1.0, 5.0) - 1.0) / 4.0

        exclude_pids = set()
        sim_sources = []
        vecs = []
        fallback_used = False
        fallback_notice = ""

        if user_id and user_id in self.user_history:
            hist_pids = self.user_history[user_id]
            exclude_pids.update(hist_pids)
            hist_idxs = [self.pid_to_idx[p] for p in hist_pids if p in self.pid_to_idx]
            if hist_idxs:
                vecs.append(np.asarray(self.tfidf_catalog[hist_idxs].mean(axis=0)))
                sim_sources.append(f"user '{self.user_names.get(user_id, user_id[:10])}' history")

        if product_id and product_id in self.pid_to_idx:
            exclude_pids.add(product_id)
            vecs.append(self.tfidf_catalog[self.pid_to_idx[product_id]])
            sim_sources.append(f"product '{product_id}'")

        if vecs:
            sims = [np.clip(cosine_similarity(v, self.tfidf_catalog).ravel(), 0.0, 1.0) for v in vecs]
            sim_arr = np.mean(sims, axis=0)
            source_desc = " + ".join(sim_sources)
        else:
            sim_arr = _minmax(self.products["bayesian_score"].to_numpy(dtype=float))
            fallback_used = True
            source_desc = "popularity prior (unseen user/product)"
            fallback_notice = "No matching user history or valid product_id supplied; using ML predicted rating + popularity fallback."

        hybrid_score = wr * rating_norm + ws * sim_arr
        mask = ~self.products["product_id"].isin(exclude_pids).to_numpy()
        if category and category != "All":
            mask &= (self.products["main_category_readable"] == category).to_numpy()

        cands = np.where(mask)[0]
        top_idxs = cands[np.argsort(-hybrid_score[cands])[:top_n]] if len(cands) else np.array([], dtype=int)

        recs = [
            self._serialize(
                int(i),
                predicted_rating=float(ml_pred[i]),
                similarity=float(sim_arr[i]),
                score=float(hybrid_score[i]),
                reason=f"{wr:.2f} × rating + {ws:.2f} × similarity ({source_desc})",
                fallback_used=fallback_used,
            )
            for i in top_idxs
        ]
        # Attach explicit hybrid_score key for clarity
        for r in recs:
            r["hybrid_score"] = r["score"]

        return {
            "formula": f"Hybrid Score = {wr:.2f} × norm(predicted_rating) + {ws:.2f} × similarity",
            "weights": {"rating": wr, "similarity": ws},
            "user_id": user_id,
            "product_id": product_id,
            "similarity_source": source_desc,
            "fallback_used": fallback_used,
            "fallback_notice": fallback_notice,
            "recommendations": recs,
        }

    def search_products(
        self,
        query: str = "",
        category: str = "All",
        sort_by: str = "bayesian",
        limit: int = 30,
    ) -> List[Dict[str, Any]]:
        df = self.products
        mask = np.ones(len(df), dtype=bool)
        if category and category != "All":
            mask &= (df["main_category_readable"] == category).to_numpy()
        if query.strip():
            q = query.strip().lower()
            mask &= (
                df["product_name"].str.lower().str.contains(q, regex=False)
                | df["leaf_category_readable"].str.lower().str.contains(q, regex=False)
                | df["product_id"].str.lower().str.contains(q, regex=False)
            ).to_numpy()
        idxs = np.where(mask)[0]
        if len(idxs) == 0:
            return []
        if sort_by == "rating":
            order = idxs[np.argsort(-df["rating"].to_numpy()[idxs])]
        elif sort_by == "discount":
            order = idxs[np.argsort(-df["discount_percentage"].to_numpy()[idxs])]
        elif sort_by == "price_asc":
            order = idxs[np.argsort(df["discounted_price"].to_numpy()[idxs])]
        else:
            order = idxs[np.argsort(-df["bayesian_score"].to_numpy()[idxs])]
        return [self._serialize(int(i)) for i in order[:limit]]
