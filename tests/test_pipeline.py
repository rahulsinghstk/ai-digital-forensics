"""
Stage 7: Testing and Evaluation
Automated test suite verifying every stage of the AI Digital Forensics pipeline:
1. Synthetic Forensic Log Collection
2. Data Preprocessing (deduplication & missing value handling)
3. Feature Extraction (numerical encoding & standardization)
4. Isolation Forest Anomaly Detection & Rule-Based Comparison
5. Result Analysis (flagging reasons, priorities & investigation steps)
"""

import unittest
import numpy as np

from src.data_generator import generate_forensic_logs
from src.preprocessor import load_and_preprocess_logs, extract_features
from src.anomaly_detector import (
    run_isolation_forest,
    run_rule_based_detection,
    compare_ai_vs_rules,
)
from src.result_analyzer import analyze_results


class TestAIDigitalForensicsPipeline(unittest.TestCase):
    def setUp(self):
        self.raw_df = generate_forensic_logs(num_normal=200, num_anomalies=20, seed=42)

    def test_stage1_log_generation(self):
        expected_cols = {
            "event_id",
            "timestamp",
            "user",
            "event_type",
            "ip_address",
            "risk_level",
            "details",
        }
        self.assertTrue(expected_cols.issubset(set(self.raw_df.columns)))
        # Raw data includes 5 intentional duplicates -> 225 rows
        self.assertEqual(len(self.raw_df), 225)

    def test_stage2_preprocessing_cleans_data(self):
        cleaned_df, stats = load_and_preprocess_logs(self.raw_df)
        self.assertEqual(stats["duplicates_removed"], 5)
        self.assertGreaterEqual(stats["missing_values_handled"], 3)
        self.assertEqual(cleaned_df["user"].isna().sum(), 0)
        self.assertEqual(cleaned_df["ip_address"].isna().sum(), 0)
        self.assertEqual(cleaned_df["risk_level"].isna().sum(), 0)

    def test_stage3_feature_extraction(self):
        cleaned_df, _ = load_and_preprocess_logs(self.raw_df)
        enriched_df, features = extract_features(cleaned_df)
        self.assertEqual(len(enriched_df), len(features))
        self.assertFalse(features.isna().any().any())
        self.assertTrue(np.issubdtype(features.to_numpy().dtype, np.floating))

    def test_stage4_and_5_detection_and_analysis(self):
        cleaned_df, _ = load_and_preprocess_logs(self.raw_df)
        enriched_df, features = extract_features(cleaned_df)
        scored_df = run_isolation_forest(enriched_df, features, contamination=0.10)
        compared_df = run_rule_based_detection(scored_df)
        final_df = analyze_results(compared_df)

        # Verify anomaly scores are normalized in [0, 1]
        self.assertGreaterEqual(final_df["anomaly_score"].min(), 0.0)
        self.assertLessEqual(final_df["anomaly_score"].max(), 1.0)

        # Verify suspicious events have reasons and investigation steps
        suspicious = final_df[final_df["status"] == "Suspicious"]
        self.assertGreater(len(suspicious), 0)
        self.assertTrue((suspicious["flagging_reason"].str.len() > 10).all())
        self.assertTrue((suspicious["investigation_steps"].str.len() > 20).all())

        # Verify comparison summary matches totals
        comp = compare_ai_vs_rules(final_df)
        self.assertEqual(comp["total_events"], len(final_df))
        self.assertEqual(
            comp["both_flagged"]
            + comp["ai_only_flagged"]
            + comp["rule_only_flagged"]
            + comp["both_normal"],
            len(final_df),
        )


if __name__ == "__main__":
    unittest.main()
