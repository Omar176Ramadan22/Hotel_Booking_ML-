from pathlib import Path

import numpy as np
import pandas as pd
from src.data.training import prepare_training_data

ROOT = Path(__file__).resolve().parent

INPUT_DIR = ROOT / "outputs" / "phase2_analysis"
OUTPUT_DIR = INPUT_DIR

MODEL_NAMES = ["xgboost", "random_forest"]

def load_predictions(model_name):
    file_path = INPUT_DIR / f"{model_name}_oof_predictions.csv"

    if not file_path.exists():
        raise FileNotFoundError(f"Missing file: {file_path}")

    return pd.read_csv(file_path)




def summarize_segment(df, segment_name, segment_values):
    temp = df.copy()
    temp["segment"] = segment_values

    results = []

    for segment, group in temp.groupby("segment", dropna=False, observed=True):
        actual = group["actual_ADR"]
        predicted = group["predicted_ADR"]

        errors = actual - predicted

        results.append({
            "segment_type": segment_name,
            "segment": segment,
            "count": len(group),
            "MAE": np.mean(np.abs(errors)),
            "RMSE": np.sqrt(np.mean(errors ** 2)),
            "mean_actual_ADR": actual.mean(),
            "mean_predicted_ADR": predicted.mean(),
            "mean_residual": errors.mean(),
        })

    return pd.DataFrame(results)

def analyze_model_segments(df):
    summaries = []

    # 1. Arrival month
    summaries.append(
        summarize_segment(
            df,
            "Arrival Month",
            df["ArrivalDateMonth"].fillna("Unknown"),
        )
    )

    # 2. Reserved room type
    summaries.append(
        summarize_segment(
            df,
            "Room Type",
            df["ReservedRoomType"].fillna("Unknown"),
        )
    )

    # 3. Length of stay
    total_nights = (
        df["StaysInWeekendNights"] + df["StaysInWeekNights"]
    )

    stay_length = pd.cut(
        total_nights,
        bins=[-1, 0, 2, 7, 14, np.inf],
        labels=["0 nights", "1-2 nights", "3-7 nights", "8-14 nights", "15+ nights"],
    )

    summaries.append(
        summarize_segment(df, "Length of Stay", stay_length)
    )

    # 4. Booking size
    total_guests = df["Adults"] + df["Children"] + df["Babies"]

    booking_size = pd.cut(
    total_guests,
    bins=[0, 1, 2, 3, 4, np.inf],
    labels=["1 guest", "2 guests", "3 guests", "4 guests", "5+ guests"]
).astype("object")

    booking_size = booking_size.fillna("Unknown guest count")

    summaries.append(
        summarize_segment(df, "Booking Size", booking_size)
    )

    # 5. High-ADR bookings
    high_adr_threshold = df["actual_ADR"].quantile(0.90)

    adr_group = pd.Series(
        np.where(
            df["actual_ADR"] >= high_adr_threshold,
            "Top 10% - High ADR",
            "Other 90%",
        ),
        index=df.index,
    )

    summaries.append(
        summarize_segment(df, "ADR Level", adr_group)
    )

    return pd.concat(summaries, ignore_index=True)

def main():
    prep = prepare_training_data(ROOT / "config.yaml")
    predictions = {}

    for model_name in MODEL_NAMES:
        predictions[model_name] = load_predictions(model_name)
        print(f"{model_name}: {len(predictions[model_name])} predictions loaded.")

    xgb = predictions["xgboost"]
    rf = predictions["random_forest"]

    if not xgb["training_row_index"].equals(rf["training_row_index"]):
        raise ValueError("The models do not contain the same training rows.")

    if not np.allclose(xgb["actual_ADR"], rf["actual_ADR"]):
        raise ValueError("The actual ADR values do not match.")

    print("\nBoth models contain the same bookings and actual ADR values.")
    all_results = []

    for model_name in MODEL_NAMES:
        print(f"\nAnalyzing {model_name}...")

        df = predictions[model_name]
        df["Babies"] = prep.X_train.loc[
            df["training_row_index"], "Babies"
        ].to_numpy()

        segment_results = analyze_model_segments(df)
        segment_results.insert(0, "model", model_name)

        output_file = OUTPUT_DIR / f"{model_name}_segment_scores.csv"
        segment_results.to_csv(output_file, index=False)

        all_results.append(segment_results)

        print(f"Saved: {output_file}")

    combined_results = pd.concat(all_results, ignore_index=True)

    combined_file = OUTPUT_DIR / "all_segment_scores.csv"
    combined_results.to_csv(combined_file, index=False)

    print(f"\nAll segment analysis saved to: {combined_file}")


if __name__ == "__main__":
    main()