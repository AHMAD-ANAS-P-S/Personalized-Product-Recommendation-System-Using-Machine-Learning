"""
Comprehensive automated tests for the AI-ML-081 Flask web application.
Tests every page, API endpoint, Top-10 contract, required fields,
cold-start fallbacks, LRU caching (miss -> hit), sample IDs, and charts.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import app as flask_app


class TestProductRecommendApp(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.client = flask_app.app.test_client()
        samples = cls.client.get("/api/samples").get_json()
        cls.sample_user = samples["sample_users"][0]["user_id"]
        cls.sample_train_prod = next(
            p["product_id"] for p in samples["sample_products"] if p["split"] == "train"
        )
        cls.sample_test_prod = next(
            (p["product_id"] for p in samples["sample_products"] if p["split"] == "test"),
            samples["sample_products"][-1]["product_id"],
        )

    def setUp(self) -> None:
        self.client.post("/api/cache/clear")

    def test_all_html_pages_render(self) -> None:
        pages = [
            "/",
            f"/user?user_id={self.sample_user}&method=hybrid",
            f"/user?user_id={self.sample_user}&method=tfidf",
            f"/user?user_id={self.sample_user}&method=svd",
            "/user?user_id=UNSEEN_USER_XYZ",
            f"/product?product_id={self.sample_train_prod}&mode=hybrid",
            f"/product?product_id={self.sample_train_prod}&mode=tfidf",
            f"/product?product_id={self.sample_train_prod}&mode=item_cosine",
            f"/product?product_id={self.sample_train_prod}&mode=svd",
            f"/product?product_id={self.sample_test_prod}&mode=item_cosine",
            f"/hybrid?user_id={self.sample_user}&w_rating=0.6&w_sim=0.4",
            f"/hybrid?user_id={self.sample_user}&product_id={self.sample_train_prod}",
            "/hybrid?user_id=UNSEEN_USER&product_id=INVALID_PID",
            "/analytics",
        ]
        for url in pages:
            resp = self.client.get(url)
            self.assertEqual(resp.status_code, 200, f"Failed page: {url}")
            html = resp.get_data(as_text=True)
            self.assertNotIn("Traceback", html, f"Traceback in {url}")
            self.assertIn("AI-ML-081", html)

    def test_user_page_shows_required_fields(self) -> None:
        resp = self.client.get(f"/user?user_id={self.sample_user}")
        html = resp.get_data(as_text=True)
        self.assertIn("Predicted Rating", html)
        self.assertIn("Similarity", html)
        self.assertIn("Sample User IDs", html)

    def test_analytics_page_shows_model_comparison(self) -> None:
        resp = self.client.get("/analytics")
        html = resp.get_data(as_text=True)
        for text in [
            "Global Average Baseline",
            "TF-IDF + Cosine",
            "SVD(50) + NearestNeighbors(10)",
            "Item-Based Cosine",
            "Hybrid (0.6 Rating + 0.4 Sim)",
            "5-Fold GroupKFold CV",
        ]:
            self.assertIn(text, html, f"Missing '{text}' on /analytics")

    def test_api_samples(self) -> None:
        r = self.client.get("/api/samples")
        self.assertEqual(r.status_code, 200)
        d = r.get_json()
        self.assertGreaterEqual(len(d["sample_users"]), 5)
        self.assertGreaterEqual(len(d["sample_products"]), 5)

    def _assert_item_fields(self, items, expected_len=10) -> None:
        self.assertEqual(len(items), expected_len)
        for item in items:
            for key in ("product_id", "product_name", "category", "predicted_rating", "similarity"):
                self.assertIn(key, item)
            self.assertTrue(1.0 <= item["predicted_rating"] <= 5.0)
            self.assertTrue(0.0 <= item["similarity"] <= 1.0)

    def test_api_user_top10_and_caching(self) -> None:
        url = f"/api/recommend/user?user_id={self.sample_user}&method=hybrid&top_n=10"
        r1 = self.client.get(url).get_json()
        self.assertFalse(r1["cache_hit"])
        self._assert_item_fields(r1["recommendations"], 10)

        r2 = self.client.get(url).get_json()
        self.assertTrue(r2["cache_hit"])
        self.assertEqual(r2["cache_stats"]["hits"], 1)
        self.assertEqual(r2["cache_stats"]["misses"], 1)

    def test_api_user_unseen_fallback(self) -> None:
        r = self.client.get("/api/recommend/user?user_id=NO_SUCH_USER&top_n=10").get_json()
        self.assertFalse(r["in_train_cf"])
        self.assertTrue(len(r["fallback_notice"]) > 0)
        self._assert_item_fields(r["recommendations"], 10)
        self.assertTrue(all(x["fallback_used"] for x in r["recommendations"]))

    def test_api_product_top10_modes_and_cold_start(self) -> None:
        for mode in ("tfidf", "item_cosine", "svd", "hybrid"):
            r = self.client.get(
                f"/api/recommend/product?product_id={self.sample_train_prod}&mode={mode}&top_n=10"
            )
            self.assertEqual(r.status_code, 200)
            d = r.get_json()
            self._assert_item_fields(d["similar"], 10)

        # Test cold-start test-split product triggers explicit fallback in item_cosine & svd
        for mode in ("item_cosine", "svd"):
            d = self.client.get(
                f"/api/recommend/product?product_id={self.sample_test_prod}&mode={mode}&top_n=10"
            ).get_json()
            self.assertTrue(d["fallback_used"])
            self.assertTrue(len(d["fallback_notice"]) > 0)
            self._assert_item_fields(d["similar"], 10)

    def test_api_product_errors(self) -> None:
        self.assertEqual(self.client.get("/api/recommend/product").status_code, 400)
        self.assertEqual(
            self.client.get("/api/recommend/product?product_id=DOES_NOT_EXIST").status_code, 404
        )
        r_page = self.client.get("/product?product_id=DOES_NOT_EXIST")
        self.assertEqual(r_page.status_code, 200)
        self.assertIn("not found", r_page.get_data(as_text=True).lower())

    def test_api_hybrid_top10_and_weights(self) -> None:
        r = self.client.get(
            f"/api/recommend/hybrid?user_id={self.sample_user}&product_id={self.sample_train_prod}&w_rating=0.6&w_sim=0.4&top_n=10"
        )
        self.assertEqual(r.status_code, 200)
        d = r.get_json()
        self.assertEqual(d["weights"]["rating"], 0.6)
        self.assertEqual(d["weights"]["similarity"], 0.4)
        self._assert_item_fields(d["recommendations"], 10)
        self.assertIn("hybrid_score", d["recommendations"][0])

    def test_all_charts_served(self) -> None:
        ov = self.client.get("/api/analytics").get_json()
        self.assertGreaterEqual(len(ov["charts"]), 21)
        for ch in ov["charts"]:
            r = self.client.get(ch["url"])
            try:
                self.assertEqual(r.status_code, 200, f"Chart failed: {ch['url']}")
                self.assertGreater(len(r.data), 1000)
            finally:
                r.close()

    def test_cache_clear_endpoint(self) -> None:
        self.client.get(f"/api/recommend/user?user_id={self.sample_user}")
        self.assertEqual(self.client.get("/api/cache/stats").get_json()["size"], 1)
        res = self.client.post("/api/cache/clear").get_json()
        self.assertEqual(res["status"], "cleared")
        self.assertEqual(res["cache_stats"]["size"], 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
