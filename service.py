"""Desktop interface for saved regression models and recorded results."""

import os
import re
import tkinter as tk
from pathlib import Path
from tkinter import ttk

from inference import EXAMPLE_BOOKING, METRICS, load_results, predict_regression


def create_app():
    results = load_results()
    selected = results.loc[results["SELECTED"]].iloc[0]["model_id"]
    root = tk.Tk()
    root.title("Hotel Booking ML - Regression")
    root.geometry("1120x780")
    root.minsize(1000, 720)
    ttk.Label(root, text="Hotel Booking ADR prediction", font=("Segoe UI", 18)).pack(anchor="w", padx=20, pady=(16, 4))
    ttk.Label(root, text="Supported historical arrivals: July 2015 to August 2017.").pack(anchor="w", padx=20)

    tabs = ttk.Notebook(root)
    tabs.pack(fill="both", expand=True, padx=20, pady=16)
    form = ttk.Frame(tabs, padding=16)
    recorded = ttk.Frame(tabs, padding=16)
    tabs.add(form, text="Predict ADR")
    tabs.add(recorded, text="Recorded model results")

    ttk.Label(form, text=f"Selected default: {selected}").grid(row=0, column=0, columnspan=4, sticky="w", pady=(0, 10))
    ttk.Label(form, text="Model version").grid(row=1, column=0, sticky="w")
    default_option = "Use selected default"
    model = tk.StringVar(value=default_option)
    ttk.Combobox(form, name="model", textvariable=model, state="readonly", width=42,
                 values=[default_option, *results["model_id"]]).grid(row=1, column=1, columnspan=3, sticky="w", pady=(0, 12))

    prediction = tk.StringVar(value="Enter a supported booking and select Predict ADR.")
    details = tk.StringVar()
    status = tk.StringVar()

    def clear_prediction(*args):
        prediction.set("Enter a supported booking and select Predict ADR.")
        details.set("")
        status.set("")

    fields = {}
    for index, (field, value) in enumerate(EXAMPLE_BOOKING.items()):
        row, column = 2 + index % 11, 2 * (index // 11)
        label = re.sub(r"(?<!^)(?=[A-Z])", " ", field)
        ttk.Label(form, text=label).grid(row=row, column=column, sticky="w", padx=(0, 10), pady=5)
        variable = tk.StringVar(value="" if value is None else str(value))
        variable.trace_add("write", clear_prediction)
        ttk.Entry(form, name=field.lower(), textvariable=variable, width=24).grid(row=row, column=column + 1, sticky="ew", padx=(0, 22), pady=5)
        fields[field] = variable
    form.columnconfigure(1, weight=1)
    form.columnconfigure(3, weight=1)
    model.trace_add("write", clear_prediction)

    def use_example():
        for field, value in EXAMPLE_BOOKING.items():
            fields[field].set("" if value is None else str(value))

    def show_prediction():
        clear_prediction()
        booking = {field: value.get().strip() for field, value in fields.items() if value.get().strip()}
        model_id = None if model.get() == default_option else model.get()
        try:
            result = predict_regression(booking, model_id=model_id)
        except (OSError, ValueError) as exc:
            prediction.set("Prediction unavailable")
            status.set(str(exc))
            return
        prediction.set(f"Predicted ADR: {result['predictions'][0]['ADR']:.2f}")
        metrics = result["recorded_metrics"]
        test = "not recorded" if metrics["test_rmse"] is None else f"{metrics['test_rmse']:.4f}"
        details.set(f"Model: {result['model_id']}\nRecorded CV RMSE: {metrics['cv_rmse_mean']:.4f}; historical held-out RMSE: {test}")
        status.set("\n".join(result["warnings"]))

    ttk.Button(form, name="predict", text="Predict ADR", command=show_prediction).grid(row=13, column=0, sticky="w", pady=16)
    ttk.Button(form, name="example", text="Use example booking", command=use_example).grid(row=13, column=1, sticky="w", pady=16)
    ttk.Label(form, name="prediction", textvariable=prediction, font=("Segoe UI", 15)).grid(row=14, column=0, columnspan=4, sticky="w")
    ttk.Label(form, textvariable=details, wraplength=950).grid(row=15, column=0, columnspan=4, sticky="w", pady=8)
    ttk.Label(form, name="status", textvariable=status, wraplength=950).grid(row=16, column=0, columnspan=4, sticky="w")

    ttk.Label(recorded, text="Saved comparison results; opening this view does not evaluate any model.").pack(anchor="w", pady=(0, 8))
    columns = ("model_id", *METRICS, "SELECTED")
    tree = ttk.Treeview(recorded, columns=columns, show="headings", height=12)
    headings = ("Model version", "CV RMSE", "CV MAE", "CV R2", "Historical test RMSE", "Default")
    for column, heading in zip(columns, headings):
        tree.heading(column, text=heading)
        tree.column(column, width=310 if column == "model_id" else 130, minwidth=85)
    for _, row in results.iterrows():
        values = [row["model_id"], *["not recorded" if row[key] != row[key] else f"{row[key]:.6f}" for key in METRICS],
                  "Yes" if row["SELECTED"] else "No"]
        tree.insert("", "end", values=values)
    tree.pack(fill="x")
    ttk.Label(recorded, text="CV scores are development results. The historical holdout was previously inspected.\nThe default follows the recorded approved selection policy, not the lowest test error.", wraplength=950).pack(anchor="w", pady=12)
    return root


if __name__ == "__main__":
    os.chdir(Path(__file__).resolve().parent)
    try:
        create_app().mainloop()
    except (OSError, ValueError, tk.TclError) as exc:
        raise SystemExit(str(exc))
