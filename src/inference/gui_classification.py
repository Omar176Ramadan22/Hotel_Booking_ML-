"""Load the five saved models and predict on raw booking fields.

Run from the project root:  python src/inference/gui_classification.py
"""
import sys
from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))  # the pickles reference classes under src.classification

NAMES = ["xgboost", "mlp", "stacking", "random_forest", "logistic_regression"]
models = {n: joblib.load(ROOT / "artifacts" / f"{n}_model.joblib") for n in NAMES}

# One booking, as a GUI form would collect it. Extra keys are ignored by models
# that do not use them; total_guests is derived automatically.
booking = {
    "LeadTime": 82,
    "ArrivalDateYear": 2017,
    "ArrivalDateMonth": "June",
    "ArrivalDateWeekNumber": 24,
    "ArrivalDateDayOfMonth": 15,
    "StaysInWeekendNights": 1,
    "StaysInWeekNights": 2,
    "Adults": 2,
    "Children": 0,
    "Babies": 0,
    "Meal": "BB",
    "Country": "PRT",
    "MarketSegment": "Online TA",
    "DistributionChannel": "TA/TO",
    "IsRepeatedGuest": 0,
    "PreviousCancellations": 1,
    "PreviousBookingsNotCanceled": 0,
    "ReservedRoomType": "A",
    "DepositType": "No Deposit",
    "CustomerType": "Transient",
    "TotalOfSpecialRequests": 0,
    "Agent": 9,       # or None
    "Company": None,  # or a numeric ID
}
X = pd.DataFrame([booking])

for name, model in models.items():
    label = int(model.predict(X)[0])
    line = f"{name:20s} predict={label}"
    if hasattr(model, "predict_proba"):
        line += f"  P(cancel)={model.predict_proba(X)[0, 1]:.4f}"
    print(line)
