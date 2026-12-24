"""EV tariff research v2.0.0: streaming, time-aligned forecast/policy evaluation.
No live charger control or payments. Original notebook models are not retrained.
"""
import argparse
import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path

MAX_GRIDS = 100_000
MAX_ROWS = 5_000_000
REQUIRED = ("timestamp", "grid_id", "count", "volume", "utilization_rate",
            "predicted_utilization_t1", "target_utilization_t1")
ELASTICITIES = (0.0, -0.2, -0.4, -0.8)

def finite(value, label, lo=0, hi=float("inf")):
    try:
        n=float(value)
    except (ValueError, TypeError):
        raise ValueError(f"Invalid numeric value for {label}") from None
    if not math.isfinite(n) or not lo<=n<=hi:
        raise ValueError(f"Out-of-range {label}")
    return n

def integer(value,label,lo=0):
    n=finite(value,label,lo)
    if not n.is_integer(): raise ValueError(f"Expected integer {label}")
    return int(n)

@dataclass(frozen=True)
class Row:
    timestamp:int
    grid:str
    capacity:float
    volume:float
    utilization:float
    prediction:float
    target:float

def parse(row):
    grid=str(row["grid_id"]).strip()
    if not grid or len(grid)>80: raise ValueError("Invalid grid ID")
    return Row(integer(row["timestamp"],"timestamp"),grid,
               finite(row["count"],"count",0.000001),
               finite(row["volume"],"volume"),
               finite(row["utilization_rate"],"utilization",0,100),
               finite(row["predicted_utilization_t1"],"prediction",0,100),
               finite(row["target_utilization_t1"],"target",0,100))

def tariff(prediction, base=15.0, low=12.0, high=18.0):
    """Original notebook policy, with bounded price levels and explicit thresholds."""
    p=finite(prediction,"prediction",0,100)
    base,low,high=finite(base,"base",.01),finite(low,"low",.01),finite(high,"high",.01)
    if not low<=base<=high: raise ValueError("Expected low <= base <= high")
    return high if p>80 else low if p<30 else base

def response(util,volume,price,elasticity,base=15.0):
    """Counterfactual linear elasticity assumption, not measured demand response.
    Bound implied occupancy at capacity and scale volume proportionally if capped."""
    util=finite(util,"utilization",0,100);volume=finite(volume,"volume");price=finite(price,"tariff",.01)
    elasticity=finite(elasticity,"elasticity",-1,0);base=finite(base,"base",.01)
    factor=max(0,1+elasticity*(price-base)/base)
    if util>0: factor=min(factor,100/util)
    return util*factor,volume*factor

def pct(old,new):
    return None if old==0 else (new-old)/old*100

class Metrics:
    def __init__(self):
        self.n=0;self.abs=0.;self.squared=0.
    def add(self,actual,pred):
        e=actual-pred;self.n+=1;self.abs+=abs(e);self.squared+=e*e
    def result(self):
        return {"mae_percentage_points":self.abs/self.n if self.n else None,
                "rmse_percentage_points":math.sqrt(self.squared/self.n) if self.n else None}

class Scenario:
    def __init__(self,elasticity):
        self.elasticity=elasticity;self.count=0
        self.rev0=self.rev1=0.;self.util0=self.util1=0.
        self.cong0=self.cong1=0;self.wait0=self.wait1=0.
        self.discounted=self.surge=0
    def add(self,pred,actual):
        price=tariff(pred);u,v=response(actual.utilization,actual.volume,price,self.elasticity)
        self.count+=1;self.rev0+=actual.volume*15;self.rev1+=v*price
        self.util0+=actual.utilization;self.util1+=u
        self.cong0+=actual.utilization>80;self.cong1+=u>80
        self.wait0+=max(0,actual.utilization-90);self.wait1+=max(0,u-90)
        self.discounted+=price<15;self.surge+=price>15
    def result(self):
        return {"elasticity_assumption":self.elasticity,"matched_timesteps":self.count,
                "revenue_proxy_base":self.rev0,"revenue_proxy_simulated":self.rev1,
                "revenue_proxy_change_pct":pct(self.rev0,self.rev1),
                "mean_utilization_base_pct":self.util0/self.count if self.count else None,
                "mean_utilization_simulated_pct":self.util1/self.count if self.count else None,
                "congestion_events_base":self.cong0,"congestion_events_simulated":self.cong1,
                "congestion_reduction_pct":None if not self.cong0 else -pct(self.cong0,self.cong1),
                "wait_proxy_base":self.wait0,"wait_proxy_simulated":self.wait1,
                "wait_proxy_reduction_pct":None if not self.wait0 else -pct(self.wait0,self.wait1),
                "discounted_timesteps":self.discounted,"surge_timesteps":self.surge}

def evaluate(rows, *, step=1, label="stored forecast evaluation"):
    if not isinstance(step,int) or step<1: raise ValueError("Step must be a positive integer")
    last={};last_timestamp=-1;nrows=0;gaps=0;target_mismatch=0
    forecasts=Metrics();persistence=Metrics();scenarios=[Scenario(e) for e in ELASTICITIES]
    for row in rows:
        nrows+=1
        if nrows>MAX_ROWS: raise ValueError("Row budget exceeded")
        cur=parse(row)
        if cur.timestamp<last_timestamp: raise ValueError("Sort rows by timestamp then grid_id before evaluation")
        last_timestamp=cur.timestamp
        previous=last.get(cur.grid)
        if previous:
            if cur.timestamp==previous.timestamp: raise ValueError("Duplicate grid/timestamp pair")
            # The stored prediction at t is applied to the actual next observation,
            # never to occupancy at t. Ignore gaps instead of matching wrong targets.
            if cur.timestamp-previous.timestamp!=step: gaps+=1
            elif abs(cur.utilization-previous.target)>1e-5: target_mismatch+=1
            else:
                forecasts.add(cur.utilization,previous.prediction)
                persistence.add(cur.utilization,previous.utilization)
                for s in scenarios:s.add(previous.prediction,cur)
        elif len(last)>=MAX_GRIDS:raise ValueError("Grid budget exceeded")
        last[cur.grid]=cur
    return {"version":"2.0.0","scope":label,
            "evidence":"Historical stored forecasts versus actual next-step observations, not retraining or proof of generalization. Scenario outcomes are simulated under assumed elasticity; revenue uses volume × tariff, not collected revenue or verified kWh.",
            "rows":nrows,"grids":len(last),"matched_pairs":forecasts.n,
            "skipped_time_gaps":gaps,"skipped_target_mismatch":target_mismatch,
            "forecast":forecasts.result(),"persistence_baseline":persistence.result(),
            "scenarios":[s.result() for s in scenarios]}

def demo():
    for t in range(8):
        for g,shift in (("A",0),("B",15)):
            values=[15,25,45,70,85,95,50,28,20]
            u=min(100,values[t]+shift);target=min(100,values[t+1]+shift)
            yield {"timestamp":t,"grid_id":g,"count":20,"volume":u/4,
                   "utilization_rate":u,"predicted_utilization_t1":max(0,target-3),
                   "target_utilization_t1":target}

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    group=ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--input",type=Path,help="Original predictions.csv from Git LFS")
    group.add_argument("--demo",action="store_true",help="Synthetic data only")
    ap.add_argument("--output",type=Path,help="Write aggregate JSON to this local file; stdout otherwise")
    ap.add_argument("--step",type=int,default=1,help="Expected delta for consecutive integer timestamps")
    args=ap.parse_args()
    try:
        if args.demo: result=evaluate(demo(),step=args.step,label="synthetic demo only")
        else:
            with args.input.open(encoding="utf-8-sig",newline="") as handle:
                reader=csv.DictReader(handle)
                if not reader.fieldnames or not set(REQUIRED).issubset(reader.fieldnames):raise ValueError("Missing required prediction columns; if this is a Git LFS pointer, run git lfs pull.")
                result=evaluate(reader,step=args.step)
        if not result["matched_pairs"]:raise ValueError("No aligned next-step observations found")
        text=json.dumps(result,indent=2,allow_nan=False)+"\n"
        if args.output:
            if args.input and args.output.resolve()==args.input.resolve():raise ValueError("Do not overwrite input")
            args.output.write_text(text,encoding="utf-8")
        else:print(text,end="")
    except (OSError,ValueError) as e:ap.exit(2,f"Evaluation failed: {e}\n")

if __name__=="__main__":main()
