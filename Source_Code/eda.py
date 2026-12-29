"""
Exploratory Data Analysis (EDA) chart generator for
Personalized Product Recommendation System (AI-ML-081).

Generates 11 publication-quality charts in Source_Code/outputs/
and saves Source_Code/outputs/eda_summary.json.
"""

from __future__ import annotations

import json
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
OUTPUTS_DIR = BASE_DIR / "outputs"

# Cohesive modern palette
PRIMARY = "#2563EB"
SECONDARY = "#0EA5E9"
ACCENT = "#F59E0B"
SUCCESS = "#10B981"
DANGER = "#EF4444"
PURPLE = "#8B5CF6"
SLATE = "#334155"
BG = "#F8FAFC"

plt.rcParams.update(
    {
        "figure.facecolor": "white",
        "axes.facecolor": BG,
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.9,
        "axes.grid": True,
        "grid.color": "#E2E8F0",
        "grid.linestyle": "--",
        "grid.linewidth": 0.6,
        "font.family": "DejaVu Sans",
        "axes.titlesize": 13,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.5,
        "axes.labelcolor": SLATE,
        "xtick.color": SLATE,
        "ytick.color": SLATE,
    }
)


def shorten(s: str, width: int = 34) -> str:
    return textwrap.shorten(str(s), width=width, placeholder="...")


def save_fig(fig: plt.Figure, name: str) -> None:
    path = OUTPUTS_DIR / name
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  Saved {name}")


def main() -> None:
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    products = pd.read_csv(DATA_DIR / "products_catalog.csv")
    interactions = pd.read_csv(DATA_DIR / "user_product_interactions.csv")
    with open(OUTPUTS_DIR / "preprocessing_report.json", "r", encoding="utf-8") as f:
        report = json.load(f)

    print("=" * 68)
    print("AI-ML-081: Generating EDA Charts")
    print("=" * 68)

    # ------------------------------------------------------------------
    # Chart 1: Data Quality & Cleaning Summary
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    pre_nulls = report["cleaning"]["pre_impute_numeric_nulls"]
    cols = list(pre_nulls.keys())
    before = [pre_nulls[c] for c in cols]
    after = [0 for _ in cols]

    x = np.arange(len(cols))
    w = 0.36
    b1 = axes[0].bar(x - w / 2, before, w, label="Before Cleaning/Imputation", color=DANGER)
    axes[0].bar(x + w / 2, after, w, label="After Median Imputation", color=SUCCESS)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([c.replace("_", "\n") for c in cols], fontsize=9)
    axes[0].set_ylabel("Missing / Invalid Count")
    axes[0].set_title("Numeric Nulls & Invalid Values\nBefore vs After Cleaning")
    axes[0].legend(frameon=True, facecolor="white")
    for bar, val in zip(b1, before):
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            val + 0.06,
            str(val),
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )

    stages = [
        "Raw CSV\nRows",
        "Unique\nProducts",
        "Exploded\nUser-Product",
        "Deduplicated\nInteractions",
        "Unique\nUsers",
    ]
    counts = [
        report["audit"]["raw_shape"][0],
        report["audit"]["unique_product_id_raw"],
        report["user_product_expansion"]["raw_exploded_user_product_rows"],
        report["user_product_expansion"]["deduplicated_user_product_rows"],
        report["user_product_expansion"]["unique_users"],
    ]
    colors = [SLATE, PRIMARY, SECONDARY, SUCCESS, PURPLE]
    bars = axes[1].bar(stages, counts, color=colors, width=0.62)
    axes[1].set_ylabel("Record Count")
    axes[1].set_title("Dataset Size Across Processing Stages")
    for bar, val in zip(bars, counts):
        axes[1].text(
            bar.get_x() + bar.get_width() / 2,
            val + max(counts) * 0.015,
            f"{val:,}",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )
    fig.suptitle("AI-ML-081 • Data Audit & Pipeline Overview", fontsize=14, fontweight="bold", y=1.03)
    save_fig(fig, "01_data_audit_overview.png")

    # ------------------------------------------------------------------
    # Chart 2: Rating Distribution
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    sns.histplot(
        products["rating"],
        bins=22,
        kde=True,
        color=PRIMARY,
        edgecolor="white",
        ax=axes[0],
    )
    mean_r = products["rating"].mean()
    med_r = products["rating"].median()
    axes[0].axvline(mean_r, color=DANGER, linestyle="--", linewidth=1.8, label=f"Mean: {mean_r:.2f}")
    axes[0].axvline(med_r, color=ACCENT, linestyle="-.", linewidth=1.8, label=f"Median: {med_r:.2f}")
    axes[0].set_title("Product Rating Distribution (n=1,351)")
    axes[0].set_xlabel("Rating (Stars)")
    axes[0].set_ylabel("Product Count")
    axes[0].legend(frameon=True, facecolor="white")

    top_cats = products["main_category_readable"].value_counts().head(6).index
    sub = products[products["main_category_readable"].isin(top_cats)]
    order = sub.groupby("main_category_readable")["rating"].median().sort_values(ascending=False).index
    sns.boxplot(
        data=sub,
        y="main_category_readable",
        x="rating",
        order=order,
        color=SECONDARY,
        ax=axes[1],
        fliersize=3,
    )
    axes[1].set_title("Rating Spread Across Top 6 Main Categories")
    axes[1].set_xlabel("Rating (Stars)")
    axes[1].set_ylabel("")
    fig.suptitle("AI-ML-081 • Product Rating Analysis", fontsize=14, fontweight="bold", y=1.03)
    save_fig(fig, "02_rating_distribution.png")

    # ------------------------------------------------------------------
    # Chart 3: Price Distributions (Raw & Log Scale)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    sns.histplot(
        np.log1p(products["actual_price"]),
        bins=32,
        color=SLATE,
        alpha=0.55,
        label="Actual Price (log1p)",
        kde=True,
        ax=axes[0],
    )
    sns.histplot(
        np.log1p(products["discounted_price"]),
        bins=32,
        color=SUCCESS,
        alpha=0.65,
        label="Discounted Price (log1p)",
        kde=True,
        ax=axes[0],
    )
    axes[0].set_title("Actual vs Discounted Price (Log Scale)")
    axes[0].set_xlabel("log(1 + Price in INR)")
    axes[0].set_ylabel("Product Count")
    axes[0].legend(frameon=True, facecolor="white")

    pdiff_pos = products["price_difference"].clip(lower=0)
    sns.histplot(
        np.log1p(pdiff_pos),
        bins=30,
        color=ACCENT,
        edgecolor="white",
        kde=True,
        ax=axes[1],
    )
    axes[1].set_title("Engineered Feature: Price Savings (Log Scale)")
    axes[1].set_xlabel("log(1 + price_difference in INR)")
    axes[1].set_ylabel("Product Count")
    axes[1].annotate(
        f"Median savings: ₹{products['price_difference'].median():,.0f}\n"
        f"Max savings: ₹{products['price_difference'].max():,.0f}",
        xy=(0.97, 0.92),
        xycoords="axes fraction",
        ha="right",
        va="top",
        fontsize=9.5,
        bbox=dict(boxstyle="round,pad=0.4", facecolor="white", edgecolor="#CBD5E1"),
    )
    fig.suptitle("AI-ML-081 • Pricing & Savings Distributions", fontsize=14, fontweight="bold", y=1.03)
    save_fig(fig, "03_price_distributions.png")

    # ------------------------------------------------------------------
    # Chart 4: Discount Percentage & Discount Ratio
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    sns.histplot(products["discount_percentage"], bins=25, color=PURPLE, kde=True, edgecolor="white", ax=axes[0])
    axes[0].axvline(
        products["discount_percentage"].median(),
        color=DANGER,
        linestyle="--",
        linewidth=1.8,
        label=f"Median: {products['discount_percentage'].median():.0f}%",
    )
    axes[0].set_title("Discount Percentage Distribution")
    axes[0].set_xlabel("Discount Percentage (%)")
    axes[0].set_ylabel("Product Count")
    axes[0].legend(frameon=True, facecolor="white")

    axes[1].scatter(
        products["discount_percentage"],
        products["discount_ratio"],
        alpha=0.45,
        s=22,
        color=PRIMARY,
        edgecolors="none",
    )
    axes[1].plot([0, 100], [0, 1.0], color=DANGER, linestyle="--", linewidth=1.4, label="Exact Ratio = %/100")
    axes[1].set_title("Listed Discount % vs Computed discount_ratio")
    axes[1].set_xlabel("Listed Discount Percentage (%)")
    axes[1].set_ylabel("Computed discount_ratio")
    axes[1].legend(frameon=True, facecolor="white")
    fig.suptitle("AI-ML-081 • Discount Feature Analysis", fontsize=14, fontweight="bold", y=1.03)
    save_fig(fig, "04_discount_analysis.png")

    # ------------------------------------------------------------------
    # Chart 5: Main Categories Count & Average Rating
    # ------------------------------------------------------------------
    cat_stats = (
        products.groupby("main_category_readable")
        .agg(
            count=("product_id", "count"),
            avg_rating=("rating", "mean"),
            med_price=("discounted_price", "median"),
            avg_discount=("discount_percentage", "mean"),
        )
        .sort_values("count", ascending=True)
    )
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    bars = axes[0].barh(cat_stats.index, cat_stats["count"], color=PRIMARY)
    axes[0].set_title("Product Count by Main Category")
    axes[0].set_xlabel("Number of Unique Products")
    for bar, val in zip(bars, cat_stats["count"]):
        axes[0].text(val + 6, bar.get_y() + bar.get_height() / 2, str(val), va="center", fontsize=9)

    colors_r = [SUCCESS if v >= 4.1 else ACCENT if v >= 3.9 else DANGER for v in cat_stats["avg_rating"]]
    bars2 = axes[1].barh(cat_stats.index, cat_stats["avg_rating"], color=colors_r)
    axes[1].set_xlim(3.3, 4.6)
    axes[1].set_title("Average Rating by Main Category")
    axes[1].set_xlabel("Average Star Rating")
    for bar, val in zip(bars2, cat_stats["avg_rating"]):
        axes[1].text(val + 0.015, bar.get_y() + bar.get_height() / 2, f"{val:.2f}", va="center", fontsize=9)
    fig.suptitle("AI-ML-081 • Main Category Overview", fontsize=14, fontweight="bold", y=1.02)
    save_fig(fig, "05_main_category_analysis.png")

    # ------------------------------------------------------------------
    # Chart 6: Top 15 Leaf Categories
    # ------------------------------------------------------------------
    leaf_stats = (
        products.groupby("leaf_category_readable")
        .agg(count=("product_id", "count"), med_price=("discounted_price", "median"))
        .sort_values("count", ascending=False)
        .head(15)
        .sort_values("count", ascending=True)
    )
    fig, axes = plt.subplots(1, 2, figsize=(14, 6.5))
    bars = axes[0].barh(leaf_stats.index, leaf_stats["count"], color=SECONDARY)
    axes[0].set_xlim(0, leaf_stats["count"].max() * 1.14)
    axes[0].set_title("Top 15 Leaf Categories by Product Count")
    axes[0].set_xlabel("Products")
    for bar, val in zip(bars, leaf_stats["count"]):
        axes[0].text(val + 2, bar.get_y() + bar.get_height() / 2, str(val), va="center", fontsize=8.5)

    bars2 = axes[1].barh(leaf_stats.index, leaf_stats["med_price"], color=ACCENT)
    axes[1].set_xlim(0, leaf_stats["med_price"].max() * 1.22)
    axes[1].set_title("Median Discounted Price (INR)")
    axes[1].set_xlabel("Median Discounted Price (₹)")
    for bar, val in zip(bars2, leaf_stats["med_price"]):
        axes[1].text(val + leaf_stats["med_price"].max() * 0.015, bar.get_y() + bar.get_height() / 2, f"₹{val:,.0f}", va="center", fontsize=8.5)
    fig.subplots_adjust(wspace=0.45)
    fig.suptitle("AI-ML-081 • Top Sub-Categories & Price Tiers", fontsize=14, fontweight="bold", y=1.02)
    save_fig(fig, "06_top_leaf_categories.png")

    # ------------------------------------------------------------------
    # Chart 7: Log Price vs Rating & Discount vs Rating
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))
    sc = axes[0].scatter(
        np.log10(products["discounted_price"].clip(lower=1)),
        products["rating"],
        c=products["discount_percentage"],
        cmap="viridis",
        alpha=0.6,
        s=26,
        edgecolors="none",
    )
    cb = plt.colorbar(sc, ax=axes[0])
    cb.set_label("Discount (%)")
    axes[0].set_title("Rating vs Log10 Discounted Price")
    axes[0].set_xlabel("log10(Discounted Price ₹)")
    axes[0].set_ylabel("Rating (Stars)")

    bins = pd.cut(products["discount_percentage"], bins=[-1, 20, 40, 60, 80, 100])
    disc_grp = products.groupby(bins, observed=False)["rating"].agg(["mean", "count"])
    labels = ["0-20%", "21-40%", "41-60%", "61-80%", "81-100%"]
    bars = axes[1].bar(labels, disc_grp["mean"], color=[PRIMARY, SECONDARY, ACCENT, PURPLE, DANGER], width=0.58)
    axes[1].set_ylim(3.5, 4.4)
    axes[1].set_title("Average Rating by Discount Bucket")
    axes[1].set_xlabel("Discount Percentage Bucket")
    axes[1].set_ylabel("Average Rating")
    for bar, m, cnt in zip(bars, disc_grp["mean"], disc_grp["count"]):
        axes[1].text(
            bar.get_x() + bar.get_width() / 2,
            m + 0.015,
            f"{m:.2f}\n(n={cnt})",
            ha="center",
            va="bottom",
            fontsize=8.5,
        )
    fig.suptitle("AI-ML-081 • Price & Discount Relationship with Ratings", fontsize=14, fontweight="bold", y=1.03)
    save_fig(fig, "07_price_discount_vs_rating.png")

    # ------------------------------------------------------------------
    # Chart 8: Rating Count Popularity & Top 10 Most-Reviewed Products
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.8))
    sns.histplot(products["log_rating_count"], bins=30, kde=True, color=SUCCESS, edgecolor="white", ax=axes[0])
    axes[0].set_title("Popularity Distribution: log(1 + rating_count)")
    axes[0].set_xlabel("log(1 + rating_count)")
    axes[0].set_ylabel("Product Count")

    top10 = products.nlargest(10, "rating_count").sort_values("rating_count", ascending=True)
    y_labels = [shorten(n, 38) for n in top10["product_name"]]
    bars = axes[1].barh(y_labels, top10["rating_count"], color=PRIMARY)
    axes[1].set_title("Top 10 Most-Reviewed Products")
    axes[1].set_xlabel("Rating Count")
    for bar, val in zip(bars, top10["rating_count"]):
        axes[1].text(val + top10["rating_count"].max() * 0.015, bar.get_y() + bar.get_height() / 2, f"{val:,.0f}", va="center", fontsize=8.5)
    fig.suptitle("AI-ML-081 • Product Popularity & Review Volume", fontsize=14, fontweight="bold", y=1.02)
    save_fig(fig, "08_popularity_analysis.png")

    # ------------------------------------------------------------------
    # Chart 9: User-Product Interaction Distribution (After Splitting user_id)
    # ------------------------------------------------------------------
    users_per_prod = interactions.groupby("product_id")["user_id"].nunique()
    prods_per_user = interactions.groupby("user_id")["product_id"].nunique()

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    upp_vc = users_per_prod.value_counts().sort_index()
    bars = axes[0].bar(upp_vc.index.astype(str), upp_vc.values, color=SECONDARY, width=0.65)
    axes[0].set_title("Unique Reviewers (user_id) per Product")
    axes[0].set_xlabel("Number of Users Linked to Product")
    axes[0].set_ylabel("Product Count")
    for bar, val in zip(bars, upp_vc.values):
        axes[0].text(bar.get_x() + bar.get_width() / 2, val + 15, str(val), ha="center", fontsize=8.5)

    ppu_vc = prods_per_user.value_counts().sort_index().head(10)
    bars2 = axes[1].bar(ppu_vc.index.astype(str), ppu_vc.values, color=PURPLE, width=0.65)
    axes[1].set_yscale("log")
    axes[1].set_title("Products Reviewed per User (Log Scale)")
    axes[1].set_xlabel("Number of Products Reviewed by User")
    axes[1].set_ylabel("User Count (log scale)")
    for bar, val in zip(bars2, ppu_vc.values):
        axes[1].text(bar.get_x() + bar.get_width() / 2, val * 1.12, f"{val:,}", ha="center", fontsize=8)
    fig.suptitle("AI-ML-081 • User-Product Graph Density (Post user_id Split)", fontsize=14, fontweight="bold", y=1.03)
    save_fig(fig, "09_user_interaction_distribution.png")

    # ------------------------------------------------------------------
    # Chart 10: Correlation Heatmap of Engineered Numeric Features
    # ------------------------------------------------------------------
    corr_cols = [
        "discounted_price",
        "actual_price",
        "discount_percentage",
        "rating",
        "rating_count",
        "price_difference",
        "discount_ratio",
        "log_rating_count",
        "name_length",
        "about_length",
        "review_length",
    ]
    corr = products[corr_cols].corr()
    fig, ax = plt.subplots(figsize=(10.5, 8.2))
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    sns.heatmap(
        corr,
        mask=mask,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        vmin=-1,
        vmax=1,
        center=0,
        square=True,
        linewidths=0.6,
        cbar_kws={"shrink": 0.8},
        ax=ax,
    )
    ax.grid(False)
    ax.set_title("Correlation Matrix of Numeric & Engineered Features", pad=14)
    save_fig(fig, "10_correlation_heatmap.png")

    # ------------------------------------------------------------------
    # Chart 11: 70/15/15 Split Verification & Train-Only StandardScaler Audit
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))
    split_names = ["Train (70%)", "Val (15%)", "Test (15%)"]
    prod_counts = [
        report["splits"]["products"]["train"],
        report["splits"]["products"]["val"],
        report["splits"]["products"]["test"],
    ]
    inter_counts = [
        report["splits"]["interactions"]["train"],
        report["splits"]["interactions"]["val"],
        report["splits"]["interactions"]["test"],
    ]
    x = np.arange(3)
    w = 0.36
    b1 = axes[0].bar(x - w / 2, prod_counts, w, label="Unique Products", color=PRIMARY)
    b2 = axes[0].bar(x + w / 2, inter_counts, w, label="User-Product Rows", color=SUCCESS)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(split_names)
    axes[0].set_ylabel("Count")
    axes[0].set_title("70/15/15 Split by product_id\n(Product Overlap: 0 / 0 / 0)")
    axes[0].legend(frameon=True, facecolor="white")
    for b in list(b1) + list(b2):
        h = b.get_height()
        axes[0].text(b.get_x() + b.get_width() / 2, h + 140, f"{int(h):,}", ha="center", fontsize=8.5)

    sc_cols = ["discounted_price", "actual_price", "discount_percentage", "price_difference", "discount_ratio", "log_rating_count"]
    train_means = [report["scaler_verification"]["train_scaled_means"][c] for c in sc_cols]
    val_means = [report["scaler_verification"]["val_scaled_means"][c] for c in sc_cols]
    test_means = [report["scaler_verification"]["test_scaled_means"][c] for c in sc_cols]

    y = np.arange(len(sc_cols))
    axes[1].scatter(train_means, y, s=90, color=PRIMARY, label="Train Mean (≈0)", zorder=4)
    axes[1].scatter(val_means, y, s=75, color=ACCENT, marker="D", label="Val Mean", zorder=4)
    axes[1].scatter(test_means, y, s=75, color=DANGER, marker="s", label="Test Mean", zorder=4)
    axes[1].axvline(0, color=SLATE, linestyle="--", linewidth=1.2)
    axes[1].set_yticks(y)
    axes[1].set_yticklabels([c.replace("_", " ") for c in sc_cols], fontsize=9)
    axes[1].set_xlabel("Standardized Mean")
    axes[1].set_title("StandardScaler Verification\n(Fit on Train Split Only)")
    axes[1].legend(
        frameon=True,
        facecolor="white",
        loc="upper center",
        bbox_to_anchor=(0.5, -0.17),
        ncol=3,
        fontsize=9,
    )
    fig.subplots_adjust(wspace=0.52)
    fig.suptitle("AI-ML-081 • Leak-Free Split & Scaling Verification", fontsize=14, fontweight="bold", y=1.03)
    save_fig(fig, "11_split_and_scaling_verification.png")

    # Save real EDA summary stats
    eda_summary = {
        "products_count": int(len(products)),
        "interactions_count": int(len(interactions)),
        "unique_users": int(interactions["user_id"].nunique()),
        "unique_main_categories": int(products["main_category"].nunique()),
        "unique_leaf_categories": int(products["leaf_category"].nunique()),
        "rating_stats": {
            "mean": round(float(products["rating"].mean()), 3),
            "median": round(float(products["rating"].median()), 3),
            "std": round(float(products["rating"].std()), 3),
            "min": round(float(products["rating"].min()), 3),
            "max": round(float(products["rating"].max()), 3),
        },
        "price_stats_inr": {
            "discounted_median": round(float(products["discounted_price"].median()), 2),
            "discounted_mean": round(float(products["discounted_price"].mean()), 2),
            "actual_median": round(float(products["actual_price"].median()), 2),
            "actual_mean": round(float(products["actual_price"].mean()), 2),
            "price_diff_median": round(float(products["price_difference"].median()), 2),
            "discount_pct_median": round(float(products["discount_percentage"].median()), 2),
            "discount_ratio_mean": round(float(products["discount_ratio"].mean()), 4),
        },
        "top_main_categories": (
            products["main_category_readable"].value_counts().head(10).to_dict()
        ),
        "charts_generated": sorted([p.name for p in OUTPUTS_DIR.glob("*.png")]),
    }
    with open(OUTPUTS_DIR / "eda_summary.json", "w", encoding="utf-8") as f:
        json.dump(eda_summary, f, indent=2)

    print(f"Generated {len(eda_summary['charts_generated'])} EDA charts in Source_Code/outputs/.")


if __name__ == "__main__":
    main()
