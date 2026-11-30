import argparse
from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--model", default=str(ROOT / "models" / "fraud_model.joblib"))
    ap.add_argument("--rule", choices=["cost", "f1"], default="cost")
    a = ap.parse_args()

    bundle = joblib.load(a.model)
    df = pd.read_csv(a.csv)
    proba = bundle["pipeline"].predict_proba(df[bundle["features"]])[:, 1]
    thr = bundle["threshold_cost" if a.rule == "cost" else "threshold_f1"]
    out = df.copy()
    out["fraud_probability"] = proba
    out["flagged"] = (proba >= thr).astype(int)
    dest = Path(a.csv).with_name(Path(a.csv).stem + "_scored.csv")
    out.to_csv(dest, index=False)
    print(f"Threshold ({a.rule}) = {thr:.3f} | flagged {int(out['flagged'].sum())} "
          f"of {len(out)} transactions -> {dest}")


if __name__ == "__main__":
    main()
