# Personalized Product Recommendation System (AI-ML-081)

**Author:** AHMAD ANAS P S (`DAS018085`)  
**Dataset:** Real Amazon India Sales Dataset (`amazon.csv` — `1,465 × 16`, `1,351` unique `product_id`s)

End-to-end, leak-free product recommendation system featuring preprocessing, feature engineering, 11 EDA charts, 8 evaluation/diagnostic charts, a 5-model benchmark suite (with 5-fold GroupKFold CV, ROC/confusion diagnostics, SVD bias-variance curve, and Leave-One-Feature-Out importance), a cached multi-page Flask web application, automated unit/integration tests, and an academic project report (`Report.docx`).

---

## Project Layout

```
d:\ProductRecommend\
├── amazon.csv                 # Original raw dataset (1,465 × 16)
├── Report.docx                # Full formatted academic report (Times New Roman 12pt, 1.5 spacing, 1" margins)
├── requirements.txt           # Pinned package versions (generated via pip freeze)
├── README.md                  # This documentation
├── screenshots\               # Live screenshots of all 5 Flask app pages
├── venv\                      # Virtual environment (outside Source_Code/)
└── Source_Code\
    ├── data\                  # Raw copy, cleaned data, product catalog, interactions, 70/15/15 splits
    ├── models\                # Saved encoders, train-only StandardScaler, TF-IDF, CF SVD(50), NN(10), tuned RF
    ├── outputs\               # 19 PNG charts (11 EDA + 8 Evaluation) & JSON audit/metrics reports
    ├── templates\             # Multi-page Jinja2 templates (base, home, user, product, hybrid, analytics)
    ├── static\css\style.css   # Application stylesheet
    ├── preprocess.py          # Cleaning, train-only median imputation, feature engineering, split, encode, scale
    ├── eda.py                 # Generates 11 EDA charts & eda_summary.json
    ├── train_models.py        # Rating regressors, Bayesian popularity & cold-start ranking evaluation
    ├── train_suite.py         # Full 5-model suite, val tuning, 5-fold GroupKFold CV, SVD curve, LOFO importance
    ├── recommender.py         # Reusable cached inference engine (SimpleLRUCache)
    ├── app.py                 # Multi-page Flask app & REST API
    ├── test_app.py            # Automated unittest suite (11 tests covering all pages, APIs, caching, charts)
    └── run_pipeline.py        # Orchestrates preprocess -> eda -> train_models
```

---

## Key Dataset Facts & Known Limitations

1. **Real raw shape:** `(1465, 16)` with `1,351` unique `product_id`s (92 products appear multiple times across 206 rows).
2. **Real anomalies cleaned:** `1` corrupted `rating` value (`'|'` on `B08L12N5H1`) and `2` missing `rating_count` values (`B0B94JPY2N`, `B0BQRJ3C47`), imputed strictly using **train-split medians**.
3. **User-product expansion:** Comma-separated `user_id` values expanded from `11,503` raw tokens to `10,604` deduplicated `(user_id, product_id)` rows across `9,050` unique users.
4. **Leakage controls:**
   - Deterministic `70/15/15` split **by `product_id`** (`Train: 945 / 7,422 rows`, `Val: 202 / 1,577 rows`, `Test: 204 / 1,605 rows`, **overlap = `0 / 0 / 0`**).
   - Imputation medians, `LabelEncoder`s (category columns), `StandardScaler`, `TfidfVectorizer`, `OneHotEncoder`, `TruncatedSVD`, `NearestNeighbors`, and supervised regressors are all **fit on train only**.
   - Hyperparameter tuning performed strictly on **validation**; test split evaluated once untouched.
5. **Dataset Mismatch Disclosure:** `amazon.csv` is a scraped **product-catalog snapshot** with top reviews concatenated into comma-separated strings per listing — not a timestamped longitudinal interaction log. Moreover, Amazon merges reviews across color/size variants having distinct `product_id` ASINs (`30/202` val products and `31/204` test products share exact `review_content` with train products), and `99.88%` sparsity prevents pure collaborative filtering from scoring cold-start unseen products.
6. **Average-Rating Limitation:** Every row contains only the **product's aggregate average star rating**, not each individual reviewer's personal star rating. Expanding comma-separated `user_id`s therefore assigns the product's aggregate rating to every reviewer on that listing, eliminating per-user rating variance and preventing collaborative filtering from learning individual strict vs. generous user rating biases.

---

## Model Results (Untouched Test Split, `n = 1,605` interactions, `204` unseen products)

Documented Hybrid formula: **`0.6 × rating_model + 0.4 × tfidf_similarity_rating`** (ML rating component selected on validation only: `RandomForest(max_depth=14, n_estimators=250)`).

| Model | MAE | RMSE | MSE | Acc ±0.5 | Precision | Recall | F1 | ROC-AUC (`≥4.0`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Global Average Baseline | 0.2037 | 0.2762 | 0.0763 | 0.9209 | 0.7489 | 1.0000 | 0.8564 | 0.5000 |
| TF-IDF + Cosine | 0.1781 | 0.2641 | 0.0697 | 0.9340 | 0.7605 | 0.9933 | 0.8615 | 0.6200 |
| SVD(50) + NearestNeighbors(10) | 0.1817 | 0.2698 | 0.0728 | 0.9196 | 0.7604 | 0.9925 | 0.8611 | 0.5656 |
| Item-Based Cosine | 0.1817 | 0.2698 | 0.0728 | 0.9196 | 0.7604 | 0.9925 | 0.8611 | 0.5656 |
| **Hybrid (`0.6 Rating + 0.4 Sim`)** | **0.1607** | **0.2299** | **0.0529** | **0.9464** | **0.8177** | **0.9443** | **0.8764** | **0.8251** |

- **Hybrid 5-Fold GroupKFold CV (grouped by `product_id`):** `RMSE = 0.2499 ± 0.0061`, `MAE = 0.1712 ± 0.0072`, `Acc@0.5 = 0.9440 ± 0.0104`, `F1 = 0.8768 ± 0.0108`, `ROC-AUC = 0.7986 ± 0.0337`.
- **Hybrid Test Confusion Matrix (`good = rating ≥ 4.0`):** `TN = 150`, `FP = 253`, `FN = 67`, `TP = 1,135`.

---

## Setup & Usage (Windows PowerShell)

```powershell
# 1. Create and activate virtual environment (outside Source_Code/)
python -m venv venv
.\venv\Scripts\Activate.ps1

# 2. Install exact pinned dependencies
pip install -r requirements.txt

# 3. Run preprocessing, EDA, and model suites (already generated)
python Source_Code\preprocess.py
python Source_Code\eda.py
python Source_Code\train_models.py
python Source_Code\train_suite.py

# 4. Run automated Flask app tests (11/11 passing)
python Source_Code\test_app.py

# 5. Start the web application at http://127.0.0.1:5000
python Source_Code\app.py
```

---

## Flask Web Pages & REST APIs

**Pages:** `/` (Home & sample IDs) • `/user` (Top 10 for `user_id`) • `/product` (Top 10 similar for `product_id`) • `/hybrid` (Hybrid `0.6 / 0.4` page) • `/analytics` (Model comparison, CV, fallback policy, 19 charts)

**APIs:** `/api/samples` • `/api/recommend/user` • `/api/recommend/product` • `/api/recommend/hybrid` • `/api/products` • `/api/analytics` (`/api/overview`) • `/api/suite` • `/api/cache/stats` • `POST /api/cache/clear`

## Dataset Source
- Amazon Sales Dataset (Kaggle): https://www.kaggle.com/datasets/karkavelrajaj/amazon-sales-dataset
