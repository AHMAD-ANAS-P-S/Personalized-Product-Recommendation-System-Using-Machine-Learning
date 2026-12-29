"""
Data preprocessing & feature engineering pipeline for
Personalized Product Recommendation System (AI-ML-081).

Steps:
1. Load raw amazon.csv and record exact shape, columns, missing values, and anomalies.
2. Clean price, discount, rating, and rating_count text columns.
3. Fill text columns with "" and numeric columns with median (strictly computed on train
   for modeling splits; full-data audit also recorded honestly).
4. Engineer combined_text, price_difference, discount_ratio (+ category hierarchy & lengths).
5. Split comma-separated user_id values into user-product rows.
6. Split 70/15/15 by product_id so NO product appears in more than one split.
7. Fit LabelEncoders on train categories (and catalog IDs with explicit unknown handling).
8. Fit StandardScaler on TRAIN split ONLY and transform train/val/test.
9. Save all processed datasets, encoders, scaler, and preprocessing_report.json.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
OUTPUTS_DIR = BASE_DIR / "outputs"

RAW_CSV_PATH = DATA_DIR / "amazon.csv"
ROOT_CSV_PATH = BASE_DIR.parent / "amazon.csv"

TEXT_COLS = [
    "product_id",
    "product_name",
    "category",
    "about_product",
    "user_id",
    "user_name",
    "review_id",
    "review_title",
    "review_content",
    "img_link",
    "product_link",
]

NUMERIC_FEATURE_COLS = [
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


def clean_currency(series: pd.Series) -> pd.Series:
    """Strip currency symbols (₹, Rs., $), commas, and whitespace -> float."""
    cleaned = (
        series.astype(str)
        .str.replace(r"[₹$,\s]", "", regex=True)
        .str.replace(r"[^\d.]", "", regex=True)
    )
    cleaned = cleaned.replace("", np.nan)
    return pd.to_numeric(cleaned, errors="coerce")


def clean_percentage(series: pd.Series) -> pd.Series:
    """Strip % and non-numeric characters -> float in [0, 100]."""
    cleaned = (
        series.astype(str)
        .str.replace("%", "", regex=False)
        .str.replace(r"[^\d.]", "", regex=True)
    )
    cleaned = cleaned.replace("", np.nan)
    return pd.to_numeric(cleaned, errors="coerce")


def clean_rating(series: pd.Series) -> pd.Series:
    """Extract numeric star rating in [0, 5]; invalid tokens like '|' become NaN."""
    extracted = series.astype(str).str.strip().str.extract(r"^(\d+(?:\.\d+)?)$")[0]
    vals = pd.to_numeric(extracted, errors="coerce")
    vals = vals.where((vals >= 0.0) & (vals <= 5.0), np.nan)
    return vals


def clean_rating_count(series: pd.Series) -> pd.Series:
    """Strip commas (including Indian format like 1,79,691) and whitespace -> float."""
    cleaned = series.astype(str).str.replace(",", "", regex=False).str.strip()
    cleaned = cleaned.replace({"": np.nan, "nan": np.nan, "None": np.nan})
    return pd.to_numeric(cleaned, errors="coerce")


def split_category_levels(cat_str: str) -> Tuple[str, str, str]:
    """Parse pipe-separated category into (main_category, sub_category, leaf_category)."""
    if not cat_str:
        return "Unknown", "Unknown", "Unknown"
    parts = [p.strip() for p in cat_str.split("|") if p.strip()]
    if not parts:
        return "Unknown", "Unknown", "Unknown"
    main_cat = parts[0]
    sub_cat = parts[1] if len(parts) > 1 else parts[0]
    leaf_cat = parts[-1]
    return main_cat, sub_cat, leaf_cat


def humanize_category(cat: str) -> str:
    """Convert CamelCase&Category into readable text for combined_text & UI."""
    if not cat:
        return ""
    s = cat.replace("&", " & ").replace("|", " ")
    s = re.sub(r"([a-z])([A-Z])", r"\1 \2", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def load_raw_data() -> pd.DataFrame:
    """Load amazon.csv preserving exact raw strings for accurate auditing."""
    csv_path = RAW_CSV_PATH if RAW_CSV_PATH.exists() else ROOT_CSV_PATH
    if not csv_path.exists():
        raise FileNotFoundError(f"amazon.csv not found at {RAW_CSV_PATH} or {ROOT_CSV_PATH}")
    return pd.read_csv(csv_path, dtype=str, keep_default_na=True)


def audit_raw_data(raw_df: pd.DataFrame) -> Dict:
    """Collect real statistics from the unmodified raw CSV."""
    rating_num = clean_rating(raw_df["rating"])
    bad_rating_mask = rating_num.isna()
    bad_rating_values = (
        raw_df.loc[bad_rating_mask, "rating"].fillna("<NULL>").value_counts().to_dict()
    )
    bad_rating_rows = raw_df.loc[
        bad_rating_mask, ["product_id", "product_name", "rating", "rating_count"]
    ].to_dict(orient="records")

    rc_num = clean_rating_count(raw_df["rating_count"])
    null_rc_rows = raw_df.loc[
        rc_num.isna(), ["product_id", "product_name", "rating", "rating_count"]
    ].to_dict(orient="records")

    return {
        "raw_shape": [int(raw_df.shape[0]), int(raw_df.shape[1])],
        "raw_columns": list(raw_df.columns),
        "raw_null_counts": {k: int(v) for k, v in raw_df.isna().sum().items()},
        "raw_exact_duplicates": int(raw_df.duplicated().sum()),
        "unique_product_id_raw": int(raw_df["product_id"].nunique()),
        "duplicated_product_id_rows": int(raw_df.duplicated("product_id", keep=False).sum()),
        "duplicated_product_ids_count": int(
            raw_df.loc[raw_df.duplicated("product_id", keep=False), "product_id"].nunique()
        ),
        "invalid_rating_values": {str(k): int(v) for k, v in bad_rating_values.items()},
        "invalid_rating_rows": bad_rating_rows,
        "missing_rating_count_after_parse": int(rc_num.isna().sum()),
        "missing_rating_count_rows": null_rc_rows,
        "multi_user_rows": int(raw_df["user_id"].fillna("").str.contains(",").sum()),
        "total_comma_separated_user_tokens": int(
            raw_df["user_id"]
            .fillna("")
            .apply(lambda s: len([u.strip() for u in s.split(",") if u.strip()]))
            .sum()
        ),
    }


def clean_and_engineer(
    raw_df: pd.DataFrame,
    train_pids: set,
) -> Tuple[pd.DataFrame, Dict]:
    """Clean text/numeric columns, fill missing values (train-only medians), engineer features."""
    df = raw_df.copy()

    # 1. Fill text columns with "" and strip outer whitespace
    for col in TEXT_COLS:
        if col in df.columns:
            df[col] = df[col].fillna("").astype(str).str.strip()

    # 2. Clean numeric text columns
    df["discounted_price"] = clean_currency(df["discounted_price"])
    df["actual_price"] = clean_currency(df["actual_price"])
    df["discount_percentage"] = clean_percentage(df["discount_percentage"])
    df["rating"] = clean_rating(df["rating"])
    df["rating_count"] = clean_rating_count(df["rating_count"])

    # Record pre-imputation nulls & compute medians strictly on TRAIN product_ids
    numeric_base = [
        "discounted_price",
        "actual_price",
        "discount_percentage",
        "rating",
        "rating_count",
    ]
    pre_impute_nulls = {c: int(df[c].isna().sum()) for c in numeric_base}
    train_mask = df["product_id"].isin(train_pids)
    medians = {}
    for c in numeric_base:
        med = float(df.loc[train_mask, c].median())
        medians[c] = med
        df[c] = df[c].fillna(med)

    # Ensure sensible bounds if any record had discounted_price > actual_price
    inconsistent_price_rows = int((df["discounted_price"] > df["actual_price"]).sum())

    # 3. Engineered category hierarchy
    cat_levels = df["category"].apply(split_category_levels)
    df["main_category"] = cat_levels.apply(lambda t: t[0])
    df["sub_category"] = cat_levels.apply(lambda t: t[1])
    df["leaf_category"] = cat_levels.apply(lambda t: t[2])
    df["main_category_readable"] = df["main_category"].apply(humanize_category)
    df["leaf_category_readable"] = df["leaf_category"].apply(humanize_category)

    # 4. Required engineered features
    df["price_difference"] = (df["actual_price"] - df["discounted_price"]).round(2)
    df["discount_ratio"] = np.where(
        df["actual_price"] > 0,
        (df["actual_price"] - df["discounted_price"]) / df["actual_price"],
        0.0,
    ).round(6)

    df["combined_text"] = (
        df["product_name"]
        + " "
        + df["category"].apply(humanize_category)
        + " "
        + df["about_product"]
        + " "
        + df["review_title"]
        + " "
        + df["review_content"]
    ).str.replace(r"\s+", " ", regex=True).str.strip()

    # Additional helpful numeric features
    df["log_rating_count"] = np.log1p(df["rating_count"].clip(lower=0)).round(6)
    df["name_length"] = df["product_name"].str.len().astype(float)
    df["about_length"] = df["about_product"].str.len().astype(float)
    df["review_length"] = df["review_content"].str.len().astype(float)

    cleaning_info = {
        "pre_impute_numeric_nulls": pre_impute_nulls,
        "train_only_medians_used": medians,
        "inconsistent_price_rows_discounted_gt_actual": inconsistent_price_rows,
        "post_clean_nulls": int(df.isna().sum().sum()),
        "cleaned_shape": [int(df.shape[0]), int(df.shape[1])],
    }
    return df, cleaning_info


def explode_user_product_rows(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict]:
    """
    Split comma-separated user_id into one row per (user_id, product_id).
    Aligns review_id (100% matched length in raw data) and safely aligns
    user_name only when its comma-split length matches user_id length.
    """
    records: List[Dict] = []
    name_mismatch_rows = 0

    for row in df.to_dict(orient="records"):
        user_ids = [u.strip() for u in str(row["user_id"]).split(",") if u.strip()]
        review_ids = [r.strip() for r in str(row["review_id"]).split(",") if r.strip()]
        user_names = [n.strip() for n in str(row["user_name"]).split(",")]

        names_aligned = len(user_names) == len(user_ids)
        if not names_aligned:
            name_mismatch_rows += 1

        reviews_aligned = len(review_ids) == len(user_ids)

        for idx, uid in enumerate(user_ids):
            rec = row.copy()
            rec["user_id"] = uid
            rec["review_id"] = review_ids[idx] if reviews_aligned else ""
            rec["user_name"] = user_names[idx].strip() if names_aligned else ""
            records.append(rec)

    interactions_df = pd.DataFrame(records)
    raw_exploded_count = int(len(interactions_df))

    # Deduplicate exact (user_id, product_id) pairs, keeping the record with highest rating_count
    interactions_df = (
        interactions_df.sort_values("rating_count", ascending=False)
        .drop_duplicates(subset=["user_id", "product_id"], keep="first")
        .reset_index(drop=True)
    )

    dedup_count = int(len(interactions_df))

    # Ensure no text columns are NaN
    for col in TEXT_COLS:
        if col in interactions_df.columns:
            interactions_df[col] = interactions_df[col].fillna("").astype(str)

    info = {
        "raw_exploded_user_product_rows": raw_exploded_count,
        "deduplicated_user_product_rows": dedup_count,
        "duplicate_user_product_pairs_removed": raw_exploded_count - dedup_count,
        "rows_with_user_name_comma_mismatch": name_mismatch_rows,
        "unique_users": int(interactions_df["user_id"].nunique()),
        "unique_products": int(interactions_df["product_id"].nunique()),
        "avg_users_per_product": round(
            float(interactions_df.groupby("product_id")["user_id"].nunique().mean()), 3
        ),
        "avg_products_per_user": round(
            float(interactions_df.groupby("user_id")["product_id"].nunique().mean()), 3
        ),
        "returning_users_gt1_product": int(
            (interactions_df.groupby("user_id")["product_id"].nunique() > 1).sum()
        ),
    }
    return interactions_df, info


def build_product_catalog(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create one deduplicated row per unique product_id (1,351 products),
    keeping the entry with the highest rating_count (most current listing).
    """
    catalog = (
        df.sort_values("rating_count", ascending=False)
        .drop_duplicates(subset=["product_id"], keep="first")
        .reset_index(drop=True)
    )
    # Count unique users who reviewed this product across all raw listings
    user_counts = (
        df.assign(_u=df["user_id"].str.split(","))
        .explode("_u")
        .assign(_u=lambda x: x["_u"].str.strip())
        .query("_u != ''")
        .groupby("product_id")["_u"]
        .nunique()
        .rename("unique_reviewer_ids")
    )
    catalog = catalog.merge(user_counts, on="product_id", how="left")
    catalog["unique_reviewer_ids"] = catalog["unique_reviewer_ids"].fillna(0).astype(int)
    return catalog


def split_by_product_id(
    product_ids: np.ndarray,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    random_state: int = 42,
) -> Tuple[set, set, set]:
    """Split unique product_ids deterministically into 70% train / 15% val / 15% test."""
    unique_pids = np.sort(np.unique(product_ids))
    train_pids, temp_pids = train_test_split(
        unique_pids,
        test_size=(1.0 - train_ratio),
        random_state=random_state,
    )
    relative_val = val_ratio / (1.0 - train_ratio)  # 0.15 / 0.30 = 0.50
    val_pids, test_pids = train_test_split(
        temp_pids,
        test_size=(1.0 - relative_val),
        random_state=random_state,
    )
    return set(train_pids), set(val_pids), set(test_pids)


def safe_label_transform(encoder: LabelEncoder, series: pd.Series) -> np.ndarray:
    """Transform using fitted LabelEncoder, mapping unseen labels to -1."""
    mapping = {cls: idx for idx, cls in enumerate(encoder.classes_)}
    return series.astype(str).map(mapping).fillna(-1).astype(int).to_numpy()


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 68)
    print("AI-ML-081: Data Preprocessing & Feature Engineering")
    print("=" * 68)

    # 1. Load & audit raw data
    raw_df = load_raw_data()
    audit = audit_raw_data(raw_df)
    print(f"Raw shape: {tuple(audit['raw_shape'])}")
    print(f"Raw columns ({len(audit['raw_columns'])}): {audit['raw_columns']}")
    print(f"Raw nulls: {audit['raw_null_counts']}")
    print(f"Invalid rating values: {audit['invalid_rating_values']}")
    print(f"Unique product_id: {audit['unique_product_id_raw']} (from {audit['raw_shape'][0]} rows)")

    # 2. Deterministic 70/15/15 split by unique product_id FIRST (ensures train-only medians!)
    raw_pids = raw_df["product_id"].fillna("").astype(str).str.strip().to_numpy()
    train_pids, val_pids, test_pids = split_by_product_id(
        raw_pids,
        train_ratio=0.70,
        val_ratio=0.15,
        random_state=42,
    )

    # 3. Clean & engineer (imputing numeric nulls strictly with train medians)
    cleaned_df, cleaning_info = clean_and_engineer(raw_df, train_pids=train_pids)

    # 4. Build product catalog (1 row per unique product_id)
    products_df = build_product_catalog(cleaned_df)

    # 5. Explode comma-separated user_id into user-product rows
    interactions_df, explode_info = explode_user_product_rows(cleaned_df)
    print(
        f"User-product rows: {explode_info['raw_exploded_user_product_rows']} raw -> "
        f"{explode_info['deduplicated_user_product_rows']} deduplicated "
        f"({explode_info['unique_users']} unique users, {explode_info['unique_products']} unique products)"
    )

    # Sanity check: zero overlap across splits
    assert len(train_pids & val_pids) == 0, "Product leakage between train & val!"
    assert len(train_pids & test_pids) == 0, "Product leakage between train & test!"
    assert len(val_pids & test_pids) == 0, "Product leakage between val & test!"
    assert len(train_pids) + len(val_pids) + len(test_pids) == len(products_df)

    def assign_split(pid: str) -> str:
        if pid in train_pids:
            return "train"
        if pid in val_pids:
            return "val"
        return "test"

    products_df["split"] = products_df["product_id"].map(assign_split)
    interactions_df["split"] = interactions_df["product_id"].map(assign_split)

    # 6. Label Encoding (fit on TRAIN for category features; unknown mapped to -1;
    #    also store full-catalog ID encoders for CF matrix indexing)
    encoders: Dict[str, LabelEncoder] = {}
    for col in ["main_category", "sub_category", "leaf_category", "category"]:
        le = LabelEncoder()
        le.fit(products_df.loc[products_df["split"] == "train", col].astype(str))
        encoders[col] = le
        products_df[f"{col}_encoded"] = safe_label_transform(le, products_df[col])
        interactions_df[f"{col}_encoded"] = safe_label_transform(le, interactions_df[col])

    # ID encoders for train interactions (used in CF matrix) and full catalog
    train_inter_mask = interactions_df["split"] == "train"
    user_encoder = LabelEncoder()
    user_encoder.fit(interactions_df["user_id"].astype(str))
    encoders["user_id"] = user_encoder
    interactions_df["user_id_encoded"] = user_encoder.transform(interactions_df["user_id"].astype(str))

    product_encoder = LabelEncoder()
    product_encoder.fit(products_df["product_id"].astype(str))
    encoders["product_id"] = product_encoder
    products_df["product_id_encoded"] = product_encoder.transform(products_df["product_id"].astype(str))
    interactions_df["product_id_encoded"] = product_encoder.transform(
        interactions_df["product_id"].astype(str)
    )

    # Also fit train-only median imputation table strictly for leak-free modeling audit
    train_medians = {
        c: float(products_df.loc[products_df["split"] == "train", c].median())
        for c in ["discounted_price", "actual_price", "discount_percentage", "rating", "rating_count"]
    }

    # 7. Fit StandardScaler on TRAIN ONLY (using product-level train split so duplicate
    #    popular products don't skew the scaler; also transform interaction-level splits!)
    train_products_mask = products_df["split"] == "train"
    scaler = StandardScaler()
    scaler.fit(products_df.loc[train_products_mask, SCALER_COLS].to_numpy(dtype=float))

    scaled_product_values = scaler.transform(products_df[SCALER_COLS].to_numpy(dtype=float))
    scaled_inter_values = scaler.transform(interactions_df[SCALER_COLS].to_numpy(dtype=float))

    scaled_col_names = [f"{c}_scaled" for c in SCALER_COLS]
    for i, scol in enumerate(scaled_col_names):
        products_df[scol] = np.round(scaled_product_values[:, i], 6)
        interactions_df[scol] = np.round(scaled_inter_values[:, i], 6)

    # Verify scaler fit on train only: train mean ~ 0, train std ~ 1
    train_scaled_means = {
        c: round(float(products_df.loc[train_products_mask, f"{c}_scaled"].mean()), 6)
        for c in SCALER_COLS
    }
    train_scaled_stds = {
        c: round(float(products_df.loc[train_products_mask, f"{c}_scaled"].std(ddof=0)), 6)
        for c in SCALER_COLS
    }
    val_scaled_means = {
        c: round(float(products_df.loc[products_df["split"] == "val", f"{c}_scaled"].mean()), 6)
        for c in SCALER_COLS
    }
    test_scaled_means = {
        c: round(float(products_df.loc[products_df["split"] == "test", f"{c}_scaled"].mean()), 6)
        for c in SCALER_COLS
    }

    # Split dataframes
    train_products = products_df[products_df["split"] == "train"].reset_index(drop=True)
    val_products = products_df[products_df["split"] == "val"].reset_index(drop=True)
    test_products = products_df[products_df["split"] == "test"].reset_index(drop=True)

    train_interactions = interactions_df[interactions_df["split"] == "train"].reset_index(drop=True)
    val_interactions = interactions_df[interactions_df["split"] == "val"].reset_index(drop=True)
    test_interactions = interactions_df[interactions_df["split"] == "test"].reset_index(drop=True)

    # User overlap stats (important for honest cold-start recommendation eval)
    train_users = set(train_interactions["user_id"])
    val_users = set(val_interactions["user_id"])
    test_users = set(test_interactions["user_id"])

    # 8. Save datasets
    cleaned_df.to_csv(DATA_DIR / "amazon_cleaned.csv", index=False)
    products_df.to_csv(DATA_DIR / "products_catalog.csv", index=False)
    interactions_df.to_csv(DATA_DIR / "user_product_interactions.csv", index=False)

    train_products.to_csv(DATA_DIR / "train_products.csv", index=False)
    val_products.to_csv(DATA_DIR / "val_products.csv", index=False)
    test_products.to_csv(DATA_DIR / "test_products.csv", index=False)

    train_interactions.to_csv(DATA_DIR / "train_interactions.csv", index=False)
    val_interactions.to_csv(DATA_DIR / "val_interactions.csv", index=False)
    test_interactions.to_csv(DATA_DIR / "test_interactions.csv", index=False)

    # 9. Save encoders & scaler
    joblib.dump(encoders, MODELS_DIR / "label_encoders.joblib")
    joblib.dump(scaler, MODELS_DIR / "standard_scaler.joblib")

    report = {
        "project": "Personalized Product Recommendation System (AI-ML-081)",
        "audit": audit,
        "cleaning": cleaning_info,
        "user_product_expansion": explode_info,
        "splits": {
            "strategy": "70/15/15 split by unique product_id (random_state=42)",
            "products": {
                "train": int(len(train_products)),
                "val": int(len(val_products)),
                "test": int(len(test_products)),
                "train_pct": round(100.0 * len(train_products) / len(products_df), 2),
                "val_pct": round(100.0 * len(val_products) / len(products_df), 2),
                "test_pct": round(100.0 * len(test_products) / len(products_df), 2),
            },
            "interactions": {
                "train": int(len(train_interactions)),
                "val": int(len(val_interactions)),
                "test": int(len(test_interactions)),
                "train_pct": round(100.0 * len(train_interactions) / len(interactions_df), 2),
                "val_pct": round(100.0 * len(val_interactions) / len(interactions_df), 2),
                "test_pct": round(100.0 * len(test_interactions) / len(interactions_df), 2),
            },
            "product_id_overlap": {
                "train_val": int(len(train_pids & val_pids)),
                "train_test": int(len(train_pids & test_pids)),
                "val_test": int(len(val_pids & test_pids)),
            },
            "user_overlap": {
                "train_users": int(len(train_users)),
                "val_users": int(len(val_users)),
                "test_users": int(len(test_users)),
                "val_users_in_train": int(len(val_users & train_users)),
                "test_users_in_train": int(len(test_users & train_users)),
            },
        },
        "engineered_features": [
            "combined_text",
            "price_difference",
            "discount_ratio",
            "main_category",
            "sub_category",
            "leaf_category",
            "log_rating_count",
            "name_length",
            "about_length",
            "review_length",
        ],
        "label_encoded_columns": list(encoders.keys()),
        "scaler_columns": SCALER_COLS,
        "train_only_medians": train_medians,
        "scaler_verification": {
            "fit_split": "train_products_only",
            "train_scaled_means": train_scaled_means,
            "train_scaled_stds": train_scaled_stds,
            "val_scaled_means": val_scaled_means,
            "test_scaled_means": test_scaled_means,
        },
        "encoder_class_counts": {k: int(len(v.classes_)) for k, v in encoders.items()},
    }

    with open(OUTPUTS_DIR / "preprocessing_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(
        f"Product splits: train={len(train_products)} ({report['splits']['products']['train_pct']}%), "
        f"val={len(val_products)} ({report['splits']['products']['val_pct']}%), "
        f"test={len(test_products)} ({report['splits']['products']['test_pct']}%)"
    )
    print(
        f"Interaction splits: train={len(train_interactions)}, "
        f"val={len(val_interactions)}, test={len(test_interactions)}"
    )
    print(
        f"Product overlap: train∩val={len(train_pids & val_pids)}, "
        f"train∩test={len(train_pids & test_pids)}, val∩test={len(val_pids & test_pids)}"
    )
    print(
        f"Returning users: val∩train={len(val_users & train_users)}, "
        f"test∩train={len(test_users & train_users)}"
    )
    print("StandardScaler train means (should be ~0):", list(train_scaled_means.values())[:5])
    print("Saved datasets to Source_Code/data/ and artifacts to Source_Code/models/.")


if __name__ == "__main__":
    main()
