import math
import unittest
from evaluate_v2 import evaluate, demo, tariff, response

def row(t,g,u,p,target,vol=1):
    return {"timestamp":t,"grid_id":g,"count":10,"volume":vol,"utilization_rate":u,"predicted_utilization_t1":p,"target_utilization_t1":target}

class EvaluateTests(unittest.TestCase):
    def test_price_boundaries(self):
        self.assertEqual([tariff(p) for p in (0,29.99,30,80,80.01,100)],[12,12,15,15,18,18])
    def test_capacity_cap_and_elasticity_zero(self):
        self.assertEqual(response(100,10,12,-.4),(100,10))
        self.assertEqual(response(50,20,18,0),(50,20))
    def test_direction_of_elasticity(self):
        self.assertLess(response(90,10,18,-.4)[0],90)
        self.assertGreater(response(20,10,12,-.4)[0],20)
    def test_forecast_alignment_and_persistence(self):
        r=evaluate([row(0,"A",20,85,90),row(1,"A",90,15,15,10)])
        self.assertEqual(r["matched_pairs"],1)
        self.assertEqual(r["forecast"]["mae_percentage_points"],5)
        self.assertEqual(r["persistence_baseline"]["mae_percentage_points"],70)
        # Price for actual timestep volume, not previous row's volume:
        self.assertEqual(r["scenarios"][0]["revenue_proxy_base"],150)
        self.assertEqual(r["scenarios"][0]["revenue_proxy_simulated"],180)
    def test_gap_and_target_mismatch_skip(self):
        r=evaluate([row(0,"A",10,20,20),row(2,"A",20,20,90),row(3,"A",30,10,10)])
        self.assertEqual(r["matched_pairs"],0)
        self.assertEqual(r["skipped_time_gaps"],1)
        self.assertEqual(r["skipped_target_mismatch"],1)
    def test_multi_grid_isolated(self):
        r=evaluate([row(0,"A",10,20,20),row(0,"B",90,85,85),row(1,"A",20,40,40),row(1,"B",85,90,90)])
        self.assertEqual(r["matched_pairs"],2);self.assertEqual(r["forecast"]["rmse_percentage_points"],0)
    def test_reject_unsorted_and_duplicates(self):
        with self.assertRaises(ValueError):evaluate([row(1,"A",10,10,10),row(0,"A",10,10,10)])
        with self.assertRaises(ValueError):evaluate([row(0,"A",10,10,10),row(0,"A",10,10,10)])
    def test_invalid_numeric(self):
        for u in (float("nan"),float("inf"),-1,101):
            with self.assertRaises(ValueError):evaluate([row(0,"A",u,50,50)])
        with self.assertRaises(ValueError):tariff(101)
        with self.assertRaises(ValueError):response(20,1,12,.1)
    def test_zero_denominator_is_null(self):
        r=evaluate([row(0,"A",0,0,0,0),row(1,"A",0,0,0,0)])
        self.assertIsNone(r["scenarios"][0]["revenue_proxy_change_pct"])
        self.assertIsNone(r["scenarios"][0]["congestion_reduction_pct"])
    def test_demo_deterministic(self):
        a=evaluate(demo());b=evaluate(demo());self.assertEqual(a,b)
        self.assertEqual(a["matched_pairs"],14);self.assertEqual(a["forecast"]["mae_percentage_points"],3)
        self.assertEqual(len(a["scenarios"]),4)
if __name__=="__main__":unittest.main()
