"""
Generate clean academic diagrams for Report.docx Proposed System section:
  - 20_proposed_flowchart.png      (End-to-end ML & serving flowchart)
  - 21_system_architecture.png     (Layered system architecture diagram)
Saved in Source_Code/outputs/.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUTPUTS_DIR = Path(__file__).resolve().parent / "outputs"


def draw_box(ax, x, y, w, h, title, subtitle="", fc="#EFF6FF", ec="#2563EB", tc="#0F172A", lw=1.6, fs=9.2):
    box = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.006,rounding_size=0.020",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
    )
    ax.add_patch(box)
    if subtitle:
        ax.text(x + w / 2, y + h * 0.67, title, ha="center", va="center", fontsize=fs, fontweight="bold", color=tc)
        ax.text(x + w / 2, y + h * 0.27, subtitle, ha="center", va="center", fontsize=fs - 1.5, color="#334155")
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=fs, fontweight="bold", color=tc)


def arrow(ax, x1, y1, x2, y2, color="#334155", lw=1.5, style="-|>"):
    a = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style, mutation_scale=13, color=color, linewidth=lw)
    ax.add_patch(a)


def make_flowchart():
    fig, ax = plt.subplots(figsize=(11.5, 8.2))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    fig.patch.set_facecolor("white")

    ax.text(
        0.5,
        0.96,
        "AI-ML-081 • Proposed System Flowchart",
        ha="center",
        va="center",
        fontsize=15,
        fontweight="bold",
        color="#0F172A",
    )

    # Row 1: Raw Data & Split FIRST
    draw_box(ax, 0.30, 0.84, 0.40, 0.075, "Raw Dataset: amazon.csv", "1,465 rows × 16 cols | 1,351 unique product_id", fc="#E2E8F0", ec="#334155")
    arrow(ax, 0.50, 0.84, 0.50, 0.79)

    # Row 2: Deterministic Split
    draw_box(ax, 0.26, 0.715, 0.48, 0.075, "70 / 15 / 15 Group Split by product_id", "Train: 945 | Val: 202 | Test: 204 (Overlap = 0/0/0)", fc="#FEF3C7", ec="#D97706")
    arrow(ax, 0.50, 0.715, 0.50, 0.665)

    # Row 3: Cleaning & Feature Engineering
    draw_box(ax, 0.19, 0.585, 0.62, 0.08, "Cleaning, Imputation & Feature Engineering", "Clean ₹ / % / rating('|'→NaN) | Train-only median | combined_text, price_difference, discount_ratio", fc="#DBEAFE", ec="#2563EB")
    arrow(ax, 0.50, 0.585, 0.50, 0.535)

    # Row 4: User-product expansion + Encoding + Train-only Scaling
    draw_box(ax, 0.06, 0.445, 0.41, 0.085, "Explode Comma-Separated user_id", "11,503 tokens → 10,604 unique pairs\n9,050 unique users", fc="#EDE9FE", ec="#7C3AED")
    draw_box(ax, 0.53, 0.445, 0.41, 0.085, "Label Encoding & StandardScaler", "Encoders + Scaler fit on TRAIN only\nVal/Test transformed strictly", fc="#EDE9FE", ec="#7C3AED")
    arrow(ax, 0.35, 0.585, 0.265, 0.53)
    arrow(ax, 0.65, 0.585, 0.735, 0.53)
    arrow(ax, 0.265, 0.445, 0.265, 0.39)
    arrow(ax, 0.735, 0.445, 0.735, 0.39)

    # Row 5: 4 Models
    draw_box(ax, 0.04, 0.285, 0.205, 0.105, "1. TF-IDF +\nCosine Sim", "ngram (1,2)\nmax_df=0.95, min_df=2", fc="#DCFCE7", ec="#059669", fs=8.3)
    draw_box(ax, 0.278, 0.285, 0.205, 0.105, "2. SVD(50) +\nNearestNbr(10)", "User-item matrix\ncosine metric", fc="#DCFCE7", ec="#059669", fs=8.3)
    draw_box(ax, 0.516, 0.285, 0.205, 0.105, "3. Item-Based\nCosine", "945×945 train\nitem similarity", fc="#DCFCE7", ec="#059669", fs=8.3)
    draw_box(ax, 0.754, 0.285, 0.206, 0.105, "Val-Tuned ML\nRating Model", "RF(d=14, n=250)\nselected on Val", fc="#DCFCE7", ec="#059669", fs=8.3)

    for cx in [0.142, 0.380, 0.618, 0.857]:
        arrow(ax, cx, 0.285, 0.50, 0.235)

    # Row 6: Hybrid Combiner + Fallback
    draw_box(ax, 0.20, 0.155, 0.60, 0.08, "Hybrid Recommender (0.6 × Rating + 0.4 × Similarity)", "Explicit Fallback: unseen product_id / user_id → category / user / global train mean", fc="#DBEAFE", ec="#1D4ED8")
    arrow(ax, 0.50, 0.155, 0.26, 0.105)
    arrow(ax, 0.50, 0.155, 0.74, 0.105)

    # Row 7: Evaluation & Flask App
    draw_box(ax, 0.07, 0.025, 0.39, 0.078, "Evaluation & Audit Suite", "MAE/RMSE/MSE/Acc±0.5 | 5-Fold Group CV\nROC/CM | SVD Curve | LOFO | 19 PNGs", fc="#F1F5F9", ec="#475569", fs=8.5)
    draw_box(ax, 0.54, 0.025, 0.39, 0.078, "Cached Flask Web Application", "/  /user  /product  /hybrid  /analytics\nLRU Cache + Sample IDs + REST APIs", fc="#0F172A", ec="#0F172A", tc="#FFFFFF", fs=8.5)
    ax.texts[-1].set_color("#CBD5E1")

    fig.savefig(OUTPUTS_DIR / "20_proposed_flowchart.png", dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("Saved 20_proposed_flowchart.png")


def make_architecture():
    fig, ax = plt.subplots(figsize=(12.0, 7.6))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    fig.patch.set_facecolor("white")

    ax.text(
        0.5,
        0.955,
        "AI-ML-081 • System Architecture Diagram",
        ha="center",
        va="center",
        fontsize=15,
        fontweight="bold",
        color="#0F172A",
    )

    # Layer containers
    layers = [
        (0.03, 0.72, 0.94, 0.19, "1. DATA & STORAGE LAYER", "#F8FAFC", "#94A3B8"),
        (0.03, 0.48, 0.94, 0.20, "2. OFFLINE ML PIPELINE & MODEL REGISTRY", "#EFF6FF", "#60A5FA"),
        (0.03, 0.24, 0.94, 0.20, "3. SERVING, CACHING & API LAYER (Flask + SimpleLRUCache)", "#F0FDF4", "#4ADE80"),
        (0.03, 0.03, 0.94, 0.17, "4. PRESENTATION LAYER (Jinja2 Multi-Page UI)", "#FAF5FF", "#C084FC"),
    ]
    for x, y, w, h, label, fc, ec in layers:
        rect = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.008,rounding_size=0.02", facecolor=fc, edgecolor=ec, linewidth=1.5, linestyle="--")
        ax.add_patch(rect)
        ax.text(x + 0.018, y + h - 0.021, label, ha="left", va="center", fontsize=8.8, fontweight="bold", color="#1E293B")

    # Layer 1 boxes
    draw_box(ax, 0.06, 0.745, 0.25, 0.115, "amazon.csv (Raw)", "1,465 × 16 | India Catalog\nTop scraped reviews", fc="#FFFFFF", ec="#475569", fs=8.8)
    draw_box(ax, 0.37, 0.745, 0.26, 0.115, "Processed Splits", "train/val/test products & pairs\n70/15/15 by product_id", fc="#FFFFFF", ec="#475569", fs=8.8)
    draw_box(ax, 0.69, 0.745, 0.25, 0.115, "Outputs & Reports", "19 PNG charts + JSON\naudit & metrics logs", fc="#FFFFFF", ec="#475569", fs=8.8)

    # Layer 2 boxes
    draw_box(ax, 0.06, 0.505, 0.20, 0.125, "preprocess.py", "Clean, impute, engineer\nEncode & train-scale", fc="#FFFFFF", ec="#2563EB", fs=8.5)
    draw_box(ax, 0.29, 0.505, 0.20, 0.125, "eda.py", "11 EDA charts &\nsummary statistics", fc="#FFFFFF", ec="#2563EB", fs=8.5)
    draw_box(ax, 0.52, 0.505, 0.20, 0.125, "train_suite.py", "TF-IDF, SVD+NN, Item-Cos\nHybrid, CV, LOFO", fc="#FFFFFF", ec="#2563EB", fs=8.5)
    draw_box(ax, 0.75, 0.505, 0.19, 0.125, "models/*.joblib", "Saved scaler, TF-IDF,\nSVD(50), NN(10), RF", fc="#DBEAFE", ec="#1D4ED8", fs=8.5)

    # Layer 3 boxes
    draw_box(ax, 0.06, 0.265, 0.27, 0.125, "recommender.py", "ProductRecommender\nHybrid 0.6R + 0.4S + fallbacks", fc="#FFFFFF", ec="#059669", fs=8.6)
    draw_box(ax, 0.365, 0.265, 0.26, 0.125, "SimpleLRUCache", "Thread-safe bounded (256)\nLive hits / misses counters", fc="#DCFCE7", ec="#059669", fs=8.6)
    draw_box(ax, 0.66, 0.265, 0.28, 0.125, "Flask app.py + REST API", "/api/recommend/*  /api/samples\n/api/analytics  /api/cache/*", fc="#FFFFFF", ec="#059669", fs=8.4)

    # Layer 4 boxes
    pages = [
        ("Home (/)", "KPIs & sample IDs"),
        ("/user", "Top 10 for user_id"),
        ("/product", "Top 10 similar"),
        ("/hybrid", "0.6R + 0.4S page"),
        ("/analytics", "Comparison & 19 PNGs"),
    ]
    pw = 0.162
    gap = 0.02
    start_x = 0.055
    for idx, (t, s) in enumerate(pages):
        draw_box(ax, start_x + idx * (pw + gap), 0.055, pw, 0.10, t, s, fc="#FFFFFF", ec="#7C3AED", fs=8.4)

    # Arrows between layers
    arrow(ax, 0.185, 0.745, 0.16, 0.63)
    arrow(ax, 0.26, 0.567, 0.29, 0.567)
    arrow(ax, 0.49, 0.567, 0.52, 0.567)
    arrow(ax, 0.72, 0.567, 0.75, 0.567)
    arrow(ax, 0.50, 0.745, 0.62, 0.63)
    arrow(ax, 0.845, 0.505, 0.195, 0.39, color="#2563EB")
    arrow(ax, 0.33, 0.327, 0.365, 0.327, color="#059669")
    arrow(ax, 0.625, 0.327, 0.66, 0.327, color="#059669")
    arrow(ax, 0.815, 0.745, 0.80, 0.39, color="#475569")
    for idx in range(5):
        cx = start_x + idx * (pw + gap) + pw / 2
        arrow(ax, 0.80, 0.265, cx, 0.155, color="#7C3AED", lw=1.15)

    fig.savefig(OUTPUTS_DIR / "21_system_architecture.png", dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("Saved 21_system_architecture.png")


if __name__ == "__main__":
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    make_flowchart()
    make_architecture()
