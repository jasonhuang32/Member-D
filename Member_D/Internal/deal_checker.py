"""AI-generated integration check only. Exclude from coursework."""
from functools import lru_cache
from pathlib import Path
from decimal import Decimal
import math
import pandas as pd
import joblib

NUM = "year car_age engine_size mileage mileage_per_year".split()
CAT = "brand model gear_type state brand_group region body_type".split()


@lru_cache(maxsize=1)
def _pipeline():
    file = Path(__file__).resolve().parents[1] / "Models" / "D5_best_classifier.joblib"
    pipe = joblib.load(file)
    if list(pipe.feature_names_in_) != NUM + ["actual_price"] + CAT:
        raise ValueError("Expected the D5 set A pipeline")
    return pipe


def check_deal(car, asking_rm, estimated_rm):
    """Use Member C's 12 engineered fields and two positive MYR amounts."""
    if set(car) != set(NUM + CAT):
        raise ValueError("Provide exactly the 12 fields from C's schema")
    row = {k: float(car[k]) for k in NUM}
    row["actual_price"] = float(asking_rm)
    if not all(math.isfinite(v) for v in [*row.values(), float(estimated_rm)]):
        raise ValueError("Non-finite value")
    if min(row["actual_price"], float(estimated_rm)) <= 0:
        raise ValueError("Prices must be positive")
    if row["car_age"] != 2024 - row["year"] or not math.isclose(
        row["mileage_per_year"], row["mileage"] / max(row["car_age"], 1), rel_tol=1e-8
    ):
        raise ValueError("Check 2024 age and annual mileage")
    for key in CAT:
        if not isinstance(car[key], str) or not car[key].strip():
            raise ValueError("Missing category " + key)
        row[key] = car[key].strip()
    pred = str(_pipeline().predict(pd.DataFrame([row]))[0])
    a, p = Decimal(str(asking_rm)), Decimal(str(estimated_rm))
    d = (a - p) / p
    band = Decimal("0.15")
    rule = "Underpriced" if d < -band else "Overpriced" if d > band else "Fair"
    return dict(classifier_label=pred, reference_label=rule, deviation=float(d))
