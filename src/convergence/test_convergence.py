import os
import sys
import unittest
import pandas as pd
import numpy as np

# Ensure project root is on path
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '../..'))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.convergence.risk_fusion import fuse_risk, get_risk_status
from src.fold_b.features.inference_pipeline import FoldBPreprocessor, FireRiskPredictor

class TestConvergenceLayer(unittest.TestCase):
    
    def test_risk_fusion_bounds(self):
        """Test that risk fusion strictly outputs between 0 and 1."""
        self.assertEqual(fuse_risk(0.0, 0.0), 0.0)
        self.assertEqual(fuse_risk(1.0, 10.0), 1.0)
        
        # Test 35/65 weighting
        self.assertAlmostEqual(fuse_risk(1.0, 0.0), 0.35)
        self.assertAlmostEqual(fuse_risk(0.0, 10.0), 0.65)
        self.assertAlmostEqual(fuse_risk(0.5, 5.0), 0.5)

    def test_get_risk_status(self):
        """Test risk status binning logic."""
        self.assertEqual(get_risk_status(0.1), 'Low')
        self.assertEqual(get_risk_status(0.39), 'Low')
        self.assertEqual(get_risk_status(0.4), 'Medium')
        self.assertEqual(get_risk_status(0.69), 'Medium')
        self.assertEqual(get_risk_status(0.7), 'High')
        self.assertEqual(get_risk_status(0.99), 'High')

    def test_inference_pipeline_mock(self):
        """Test the preprocessing pipeline handles raw inputs and creates correct shape."""
        # Create a mock raw incident matching the Edmonton data schema
        raw_data = pd.DataFrame([{
            'neighbourhood_name': 'Downtown',
            'dispatch_datetime': '2026-05-01 23:30:00',
            'latitude': 53.5461,
            'longitude': -113.4938,
            'unit_responses': 2,
            'equipment_assigned': 'PUMPER, LADDER',
            'response_code': 'A',
            'event_type_group': 'Fire'
        }])
        
        try:
            preprocessor = FoldBPreprocessor("outputs/models")
            processed_df = preprocessor.preprocess(raw_data)
            
            # Check shape matches FEATURE_COLUMNS
            from Model.utils import FEATURE_COLUMNS
            self.assertEqual(list(processed_df.columns), FEATURE_COLUMNS)
            
            # Check is_night logic was applied correctly (23:30 should be night)
            self.assertEqual(processed_df['is_night'].iloc[0], 1)
            
        except FileNotFoundError:
            self.skipTest("Required artifacts (encoder, stats) not found. Run training notebook first.")

if __name__ == '__main__':
    unittest.main()
