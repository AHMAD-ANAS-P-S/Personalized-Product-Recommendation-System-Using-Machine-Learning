"""
Clean Multi-Page Flask Application for
Personalized Product Recommendation System (AI-ML-081).

Pages:
  /            Home & Quick Launcher with real sample IDs
  /user        Top 10 personalized recommendations for a user_id
  /product     Top 10 similar products for a product_id
  /hybrid      Dedicated Hybrid page (0.6 * rating + 0.4 * similarity)
  /analytics   Analytics dashboard, model comparison, CV & 19 charts

APIs (with LRU caching & hit/miss stats):
  /api/samples
  /api/recommend/user
  /api/recommend/product
  /api/recommend/hybrid
  /api/products
  /api/analytics  (alias: /api/overview)
  /api/suite
  /api/cache/stats
  POST /api/cache/clear
"""

from __future__ import annotations

from flask import Flask, abort, jsonify, render_template, request, send_from_directory

from recommender import BASE_DIR, OUTPUTS_DIR, ProductRecommender

app = Flask(
    __name__,
    template_folder=str(BASE_DIR / "templates"),
    static_folder=str(BASE_DIR / "static"),
)

engine = ProductRecommender()

CHART_TITLES = {
    "01_data_audit_overview.png": "Data Audit & Pipeline Overview",
    "02_rating_distribution.png": "Product Rating Distribution",
    "03_price_distributions.png": "Price & Savings Distributions (Log Scale)",
    "04_discount_analysis.png": "Discount % & Discount Ratio Analysis",
    "05_main_category_analysis.png": "Main Category Count & Average Rating",
    "06_top_leaf_categories.png": "Top 15 Sub-Categories & Price Tiers",
    "07_price_discount_vs_rating.png": "Price & Discount vs Ratings",
    "08_popularity_analysis.png": "Review Volume & Top 10 Most-Reviewed",
    "09_user_interaction_distribution.png": "User-Product Graph Density (Post Split)",
    "10_correlation_heatmap.png": "Numeric & Engineered Feature Correlations",
    "11_split_and_scaling_verification.png": "70/15/15 Split & Train-Only Scaler Audit",
    "12_rating_model_comparison.png": "Cold-Start Rating Model Comparison",
    "13_best_model_diagnostics.png": "Best Rating Model Diagnostics",
    "14_recommender_evaluation.png": "Cold-Start Recommender Ranking Evaluation",
    "15_model_comparison_metrics.png": "Test Comparison: MAE, RMSE, MSE, Acc±0.5",
    "16_classification_roc_confusion.png": "ROC Curves & Hybrid Confusion Matrix (≥4.0)",
    "17_svd_train_vs_val_rmse.png": "Train vs Validation RMSE Across SVD Sizes",
    "18_lofo_feature_importance.png": "Leave-One-Feature-Out (LOFO) Importance",
    "19_hybrid_5fold_group_cv.png": "Hybrid 5-Fold GroupKFold CV Results",
    "20_proposed_flowchart.png": "Proposed System Flowchart",
    "21_system_architecture.png": "System Architecture Diagram",
}


def _chart_list():
    charts = []
    for p in sorted(OUTPUTS_DIR.glob("*.png")):
        charts.append(
            {
                "filename": p.name,
                "title": CHART_TITLES.get(p.name, p.stem.replace("_", " ").title()),
                "url": f"/outputs/{p.name}",
                "group": "Evaluation" if p.name[:2] in {"12", "13", "14", "15", "16", "17", "18", "19"} else "EDA",
            }
        )
    return charts


def _safe_int(val, default: int, lo: int = 1, hi: int = 50) -> int:
    try:
        return min(max(int(val), lo), hi)
    except (TypeError, ValueError):
        return default


def _safe_float(val, default: float) -> float:
    try:
        return float(val)
    except (TypeError, ValueError):
        return default


# ------------------------------------------------------------------
# HTML Pages
# ------------------------------------------------------------------
@app.route("/")
def home():
    return render_template(
        "home.html",
        active_page="home",
        sample_users=engine.sample_users[:8],
        sample_products=engine.sample_products[:8],
        pre=engine.preprocessing_report,
        suite=engine.suite_metrics,
        charts_count=len(_chart_list()),
    )


@app.route("/user")
def user_page():
    user_id = request.args.get("user_id", "").strip()
    if not user_id and engine.sample_users:
        user_id = engine.sample_users[0]["user_id"]
    method = request.args.get("method", "hybrid").lower()
    category = request.args.get("category", "All")
    top_n = _safe_int(request.args.get("top_n", 10), 10, 1, 30)
    max_price_raw = request.args.get("max_price", "").strip()
    max_price = _safe_float(max_price_raw, 0.0) if max_price_raw else None

    result = engine.recommend_for_user(
        user_id=user_id,
        top_n=top_n,
        method=method,
        category=category,
        max_price=max_price,
    )
    return render_template(
        "user.html",
        active_page="user",
        result=result,
        user_id=user_id,
        method=method,
        category=category,
        top_n=top_n,
        max_price=max_price_raw,
        categories=engine.main_categories,
        sample_users=engine.sample_users,
        cache_stats=engine.cache.stats(),
    )


@app.route("/product")
def product_page():
    product_id = request.args.get("product_id", "").strip()
    if not product_id and engine.sample_products:
        product_id = engine.sample_products[0]["product_id"]
    mode = request.args.get("mode", "hybrid").lower()
    top_n = _safe_int(request.args.get("top_n", 10), 10, 1, 30)

    result = engine.recommend_similar_products(product_id=product_id, top_n=top_n, mode=mode)
    return render_template(
        "product.html",
        active_page="product",
        result=result,
        product_id=product_id,
        mode=mode,
        top_n=top_n,
        sample_products=engine.sample_products,
        cache_stats=engine.cache.stats(),
    )


@app.route("/hybrid")
def hybrid_page():
    user_id = request.args.get("user_id", "").strip()
    product_id = request.args.get("product_id", "").strip()
    if "user_id" not in request.args and "product_id" not in request.args:
        user_id = engine.sample_users[0]["user_id"] if engine.sample_users else ""
        product_id = ""
    w_rating = _safe_float(request.args.get("w_rating", 0.6), 0.6)
    w_sim = _safe_float(request.args.get("w_sim", 0.4), 0.4)
    category = request.args.get("category", "All")
    top_n = _safe_int(request.args.get("top_n", 10), 10, 1, 30)

    result = engine.recommend_hybrid(
        user_id=user_id,
        product_id=product_id,
        w_rating=w_rating,
        w_sim=w_sim,
        top_n=top_n,
        category=category,
    )
    return render_template(
        "hybrid.html",
        active_page="hybrid",
        result=result,
        user_id=user_id,
        product_id=product_id,
        w_rating=w_rating,
        w_sim=w_sim,
        category=category,
        top_n=top_n,
        categories=engine.main_categories,
        sample_users=engine.sample_users,
        sample_products=engine.sample_products,
        cache_stats=engine.cache.stats(),
    )


@app.route("/analytics")
def analytics_page():
    return render_template(
        "analytics.html",
        active_page="analytics",
        pre=engine.preprocessing_report,
        eda=engine.eda_summary,
        metrics=engine.metrics,
        suite=engine.suite_metrics,
        charts=_chart_list(),
        cache_stats=engine.cache.stats(),
    )


# ------------------------------------------------------------------
# Output Chart Static Route
# ------------------------------------------------------------------
@app.route("/outputs/<path:filename>")
def serve_output(filename: str):
    target = (OUTPUTS_DIR / filename).resolve()
    if not str(target).startswith(str(OUTPUTS_DIR.resolve())) or not target.exists():
        abort(404)
    return send_from_directory(str(OUTPUTS_DIR), filename)


# ------------------------------------------------------------------
# JSON REST APIs
# ------------------------------------------------------------------
@app.route("/api/samples")
def api_samples():
    return jsonify(
        {
            "sample_users": engine.sample_users,
            "sample_products": engine.sample_products,
            "categories": engine.main_categories,
        }
    )


@app.route("/api/recommend/user")
def api_recommend_user():
    user_id = request.args.get("user_id", "").strip()
    if not user_id and engine.sample_users:
        user_id = engine.sample_users[0]["user_id"]
    method = request.args.get("method", "hybrid").lower()
    category = request.args.get("category", "All")
    top_n = _safe_int(request.args.get("top_n", 10), 10, 1, 30)
    max_price_raw = request.args.get("max_price", "").strip()
    max_price = _safe_float(max_price_raw, 0.0) if max_price_raw else None
    result = engine.recommend_for_user(user_id, top_n=top_n, method=method, category=category, max_price=max_price)
    result["cache_stats"] = engine.cache.stats()
    return jsonify(result)


@app.route("/api/recommend/product")
def api_recommend_product():
    product_id = request.args.get("product_id", "").strip()
    if not product_id:
        return jsonify({"error": "product_id query parameter is required."}), 400
    mode = request.args.get("mode", "hybrid").lower()
    top_n = _safe_int(request.args.get("top_n", 10), 10, 1, 30)
    result = engine.recommend_similar_products(product_id, top_n=top_n, mode=mode)
    if result.get("error"):
        return jsonify(result), 404
    result["cache_stats"] = engine.cache.stats()
    return jsonify(result)


@app.route("/api/recommend/hybrid")
def api_recommend_hybrid():
    user_id = request.args.get("user_id", "").strip()
    product_id = request.args.get("product_id", "").strip()
    w_rating = _safe_float(request.args.get("w_rating", 0.6), 0.6)
    w_sim = _safe_float(request.args.get("w_sim", 0.4), 0.4)
    category = request.args.get("category", "All")
    top_n = _safe_int(request.args.get("top_n", 10), 10, 1, 30)
    result = engine.recommend_hybrid(
        user_id=user_id,
        product_id=product_id,
        w_rating=w_rating,
        w_sim=w_sim,
        top_n=top_n,
        category=category,
    )
    result["cache_stats"] = engine.cache.stats()
    return jsonify(result)


@app.route("/api/products")
def api_products():
    q = request.args.get("q", "")
    category = request.args.get("category", "All")
    sort_by = request.args.get("sort", "bayesian")
    limit = _safe_int(request.args.get("limit", 24), 24, 1, 100)
    items = engine.search_products(query=q, category=category, sort_by=sort_by, limit=limit)
    return jsonify({"count": len(items), "products": items})


@app.route("/api/analytics")
@app.route("/api/overview")
def api_analytics():
    return jsonify(
        {
            "preprocessing": engine.preprocessing_report,
            "eda": engine.eda_summary,
            "metrics": engine.metrics,
            "suite_metrics": engine.suite_metrics,
            "charts": _chart_list(),
            "sample_users": engine.sample_users,
            "sample_products": engine.sample_products,
            "cache_stats": engine.cache.stats(),
        }
    )


@app.route("/api/suite")
def api_suite():
    return jsonify(engine.suite_metrics)


@app.route("/api/cache/stats")
def api_cache_stats():
    return jsonify(engine.cache.stats())


@app.route("/api/cache/clear", methods=["POST"])
def api_cache_clear():
    engine.cache.clear()
    return jsonify({"status": "cleared", "cache_stats": engine.cache.stats()})


if __name__ == "__main__":
    import os

    port = int(os.environ.get("PORT", "5000"))
    app.run(host="127.0.0.1", port=port, debug=False)
