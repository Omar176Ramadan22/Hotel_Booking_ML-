"""Functional PySide6 desktop GUI for Hotel Booking ML.

Run from the repository root:
    python -m src.gui.app

The GUI calls the project's existing inference/service modules. It does not
train models or duplicate the fitted preprocessing pipelines.
"""
from __future__ import annotations

import calendar
import html
import math
import sys
from datetime import date, timedelta
from typing import Any

from PySide6.QtCore import Qt, QSize
from PySide6.QtGui import QDoubleValidator, QIntValidator, QFont
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

APP_NAME = "Hotel Booking ML"
MONTHS = list(calendar.month_name)[1:]

STYLESHEET = r"""
QWidget { background:#0b1020; color:#e9eef9; font-family:"Inter","SF Pro Display","Arial"; font-size:13px; }
QFrame#Sidebar { background:#0d1528; border-right:1px solid #202c45; }
QFrame#BrandMark { background:#5b6cff; border:0; border-radius:12px; }
QLabel#BrandTitle { color:#f6f7fb; font-size:15px; font-weight:800; letter-spacing:1px; background:transparent; }
QLabel#BrandCaption, QLabel#Eyebrow { color:#8e9dbb; font-size:10px; font-weight:800; letter-spacing:2px; background:transparent; }
QLabel#PageTitle { color:#f5f7fc; font-size:29px; font-weight:800; background:transparent; }
QLabel#PageSubtitle { color:#a3afc7; font-size:13px; background:transparent; }
QLabel#SectionTitle { color:#f1f4fb; font-size:16px; font-weight:750; background:transparent; }
QLabel#Muted { color:#8d9ab4; background:transparent; }
QLabel#FieldLabel { color:#c8d2e5; font-size:12px; font-weight:650; background:transparent; }
QLabel#HelpText { color:#8291ad; font-size:11px; background:transparent; }
QLabel#StatusDot { color:#61d6ab; font-size:11px; font-weight:800; background:transparent; }
QLabel#CardTitle { color:#f2f5fc; font-size:17px; font-weight:750; background:transparent; }
QLabel#CardDescription { color:#a0aec6; font-size:12px; background:transparent; }
QPushButton#NavButton { color:#9eacc7; background:transparent; border:1px solid transparent; border-radius:10px; text-align:left; padding:12px 14px; font-size:13px; font-weight:650; }
QPushButton#NavButton:hover { color:#fff; background:#17243d; }
QPushButton#NavButton[active="true"] { color:#fff; background:#1d2c4d; border:1px solid #354b78; }
QPushButton#PrimaryButton { color:#fff; background:#5869f2; border:1px solid #7180ff; border-radius:10px; padding:11px 18px; font-weight:750; }
QPushButton#PrimaryButton:hover { background:#6978ff; }
QPushButton#PrimaryButton:pressed { background:#4656dc; }
QPushButton#QuietButton { color:#cbd5e7; background:#18243c; border:1px solid #2b3a5b; border-radius:9px; padding:9px 14px; font-weight:650; }
QPushButton#QuietButton:hover { background:#223251; border-color:#506792; }
QFrame#HeroPanel { background:#151f38; border:1px solid #2a3c63; border-radius:20px; }
QFrame#TaskCard { background:#121c31; border:1px solid #293957; border-radius:17px; }
QFrame#TaskCard:hover { background:#172440; border:1px solid #5268a3; }
QFrame#StatCard, QFrame#ContentPanel { background:#111b30; border:1px solid #263653; border-radius:15px; }
QFrame#IconTile { border:0; border-radius:12px; }
QFrame#Divider { background:#2a3a59; max-height:1px; border:0; }
QLineEdit, QComboBox { color:#edf2fc; background:#0d172b; border:1px solid #30415f; border-radius:8px; padding:9px 10px; selection-background-color:#566bf2; min-height:20px; }
QLineEdit:focus, QComboBox:focus { border:1px solid #7185ff; background:#101d35; }
QComboBox::drop-down { border:0; width:26px; }
QComboBox QAbstractItemView { color:#edf2fc; background:#17233b; border:1px solid #3a4d70; selection-background-color:#4359ca; padding:5px; }
QScrollArea { border:0; background:transparent; }
QScrollBar:vertical { background:#0b1426; width:10px; margin:3px; border-radius:5px; }
QScrollBar::handle:vertical { background:#354565; min-height:25px; border-radius:5px; }
QScrollBar::handle:vertical:hover { background:#53698f; }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height:0; }
QStatusBar { color:#8e9bb6; background:#0d1528; border-top:1px solid #202c45; }
"""

CATEGORY_CHOICES = {
    "ArrivalDateMonth": MONTHS,
    "Meal": ["BB", "HB", "FB", "SC", "Undefined"],
    "Country": ["PRT", "GBR", "FRA", "ESP", "DEU", "ITA", "IRL", "USA", "NLD"],
    "MarketSegment": ["Online TA", "Offline TA/TO", "Direct", "Groups", "Corporate", "Complementary", "Aviation"],
    "DistributionChannel": ["TA/TO", "Direct", "Corporate", "GDS"],
    "ReservedRoomType": list("ABCDEFGHILP"),
    "DepositType": ["No Deposit", "Non Refund", "Refundable"],
    "CustomerType": ["Transient", "Transient-Party", "Contract", "Group"],
}

CLASSIFICATION_EXAMPLE = {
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
    "Agent": 9,
    "Company": None,
}

INTEGER_FIELDS = {
    "LeadTime", "ArrivalDateYear", "ArrivalDateWeekNumber", "ArrivalDateDayOfMonth",
    "StaysInWeekendNights", "StaysInWeekNights", "Adults", "Children", "Babies",
    "IsRepeatedGuest", "PreviousCancellations", "PreviousBookingsNotCanceled",
    "TotalOfSpecialRequests", "Agent", "Company", "TotalNights", "TotalGuests",
}
OPTIONAL_FIELDS = {"Children", "Country", "Agent", "Company"}


def _label(text: str, object_name: str = "FieldLabel") -> QLabel:
    widget = QLabel(text)
    widget.setObjectName(object_name)
    return widget


def _panel(title: str | None = None) -> tuple[QFrame, QVBoxLayout]:
    frame = QFrame()
    frame.setObjectName("ContentPanel")
    layout = QVBoxLayout(frame)
    layout.setContentsMargins(20, 18, 20, 18)
    layout.setSpacing(12)
    if title:
        layout.addWidget(_label(title, "SectionTitle"))
    return frame, layout


def _to_int(value: str, field: str, optional: bool = False) -> int | None:
    text = value.strip()
    if not text and optional:
        return None
    if not text:
        raise ValueError(f"Please enter {field}.")
    try:
        number = int(float(text))
    except ValueError as exc:
        raise ValueError(f"{field} must be a whole number.") from exc
    if str(number) != text and not text.endswith(".0"):
        # int(float()) would silently accept 2.5; reject it explicitly.
        try:
            if float(text) != number:
                raise ValueError
        except ValueError as exc:
            raise ValueError(f"{field} must be a whole number.") from exc
    if number < 0:
        raise ValueError(f"{field} cannot be negative.")
    return number


def _to_float(value: str, field: str) -> float:
    text = value.strip()
    if not text:
        raise ValueError(f"Please enter {field}.")
    try:
        number = float(text)
    except ValueError as exc:
        raise ValueError(f"{field} must be a number.") from exc
    if not math.isfinite(number):
        raise ValueError(f"{field} must be a finite number.")
    return number


class TaskCard(QFrame):
    def __init__(self, icon: str, title: str, description: str, accent: str, on_open):
        super().__init__()
        self.setObjectName("TaskCard")
        self.setMinimumHeight(220)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 19, 20, 17)
        layout.setSpacing(11)
        tile = QFrame()
        tile.setObjectName("IconTile")
        tile.setFixedSize(48, 48)
        tile.setStyleSheet(f"background:{accent};")
        tile_layout = QVBoxLayout(tile)
        tile_layout.setContentsMargins(0, 0, 0, 0)
        icon_label = QLabel(icon)
        icon_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        icon_label.setStyleSheet("font-size:24px;font-weight:800;color:white;background:transparent;")
        tile_layout.addWidget(icon_label)
        layout.addWidget(tile)
        layout.addWidget(_label(title, "CardTitle"))
        desc = _label(description, "CardDescription")
        desc.setWordWrap(True)
        layout.addWidget(desc)
        layout.addStretch(1)
        button = QPushButton(f"Open {title}   →")
        button.setObjectName("QuietButton")
        button.setCursor(Qt.CursorShape.PointingHandCursor)
        button.clicked.connect(on_open)
        layout.addWidget(button)


class StatCard(QFrame):
    def __init__(self, label: str, value: str, note: str):
        super().__init__()
        self.setObjectName("StatCard")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 13, 16, 13)
        layout.setSpacing(5)
        layout.addWidget(_label(label.upper(), "Eyebrow"))
        value_label = QLabel(value)
        value_label.setStyleSheet("font-size:22px;font-weight:850;color:#f5f7fc;background:transparent;")
        layout.addWidget(value_label)
        note_label = _label(note, "HelpText")
        note_label.setWordWrap(True)
        layout.addWidget(note_label)


class HomePage(QWidget):
    def __init__(self, navigate):
        super().__init__()
        root = QVBoxLayout(self)
        root.setContentsMargins(34, 28, 34, 24)
        root.setSpacing(19)
        root.addWidget(_label("MACHINE LEARNING WORKSPACE", "Eyebrow"))
        root.addWidget(_label("Hotel Booking Intelligence", "PageTitle"))
        root.addWidget(_label("Choose a task to explore your booking data with machine learning.", "PageSubtitle"))

        hero = QFrame()
        hero.setObjectName("HeroPanel")
        hero_layout = QHBoxLayout(hero)
        hero_layout.setContentsMargins(25, 20, 25, 20)
        hero_text = QVBoxLayout()
        hero_text.addWidget(_label("YOUR ANALYTICS WORKSPACE", "Eyebrow"))
        hero_title = QLabel("From booking data\nto smarter decisions.")
        hero_title.setStyleSheet("font-size:24px;font-weight:850;color:#f5f7ff;background:transparent;")
        hero_text.addWidget(hero_title)
        copy = _label("Run predictions, compare model behavior, and understand booking segments — all in one place.", "PageSubtitle")
        copy.setWordWrap(True)
        hero_text.addWidget(copy)
        hero_layout.addLayout(hero_text, 1)
        art = QLabel("✦")
        art.setAlignment(Qt.AlignmentFlag.AlignCenter)
        art.setFixedWidth(145)
        art.setStyleSheet("color:#8392ff;font-size:94px;background:transparent;")
        hero_layout.addWidget(art)
        root.addWidget(hero)

        row = QHBoxLayout()
        row.addWidget(_label("Choose your workflow", "SectionTitle"))
        row.addStretch(1)
        row.addWidget(_label("SELECT A MODULE", "Eyebrow"))
        root.addLayout(row)
        cards = QGridLayout()
        cards.setSpacing(14)
        cards.addWidget(TaskCard("↗", "Regression", "Estimate the Average Daily Rate (ADR) for a hotel booking.", "#253a67", lambda: navigate("regression")), 0, 0)
        cards.addWidget(TaskCard("◎", "Classification", "Estimate the probability that a hotel booking will be canceled.", "#17483f", lambda: navigate("classification")), 0, 1)
        cards.addWidget(TaskCard("⌘", "Clustering", "Discover the booking segment that best matches a new reservation.", "#493263", lambda: navigate("clustering")), 0, 2)
        for col in range(3):
            cards.setColumnStretch(col, 1)
        root.addLayout(cards)
        stats = QHBoxLayout()
        stats.addWidget(StatCard("ML tasks", "03", "Regression · Classification · Clustering"))
        stats.addWidget(StatCard("Workspace", "LOCAL", "Using your saved model artifacts"))
        stats.addWidget(StatCard("Mode", "INFERENCE", "Predictions do not retrain models"))
        root.addLayout(stats)
        root.addStretch(1)


class FormPage(QWidget):
    """Shared form layout helpers for individual ML workflows."""
    def __init__(self, title: str, eyebrow: str, description: str, accent: str):
        super().__init__()
        outer = QVBoxLayout(self)
        outer.setContentsMargins(30, 23, 30, 24)
        outer.setSpacing(13)
        outer.addWidget(_label(eyebrow.upper(), "Eyebrow"))
        outer.addWidget(_label(title, "PageTitle"))
        subtitle = _label(description, "PageSubtitle")
        subtitle.setWordWrap(True)
        outer.addWidget(subtitle)

        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        body = QWidget()
        self.body_layout = QVBoxLayout(body)
        self.body_layout.setContentsMargins(0, 2, 7, 6)
        self.body_layout.setSpacing(13)
        self.scroll.setWidget(body)
        outer.addWidget(self.scroll, 1)

        self.form_panel, self.form_layout = _panel()
        self.result_panel, self.result_layout = _panel("Prediction result")
        self.result_label = QLabel("Complete the inputs, then select Predict.")
        self.result_label.setWordWrap(True)
        self.result_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.result_label.setStyleSheet("color:#aab8d0;background:transparent;line-height:1.5;")
        self.result_layout.addWidget(self.result_label)

        columns = QHBoxLayout()
        columns.setSpacing(13)
        columns.addWidget(self.form_panel, 7)
        columns.addWidget(self.result_panel, 4)
        self.body_layout.addLayout(columns)

        self.fields: dict[str, QWidget] = {}
        self.accent = accent

    def add_field_grid(self, layout: QVBoxLayout, specs: list[tuple[str, str, Any]], columns: int = 2):
        grid = QGridLayout()
        grid.setHorizontalSpacing(18)
        grid.setVerticalSpacing(12)
        for index, (key, label, default) in enumerate(specs):
            row, col = divmod(index, columns)
            cell = QWidget()
            cell_layout = QVBoxLayout(cell)
            cell_layout.setContentsMargins(0, 0, 0, 0)
            cell_layout.setSpacing(5)
            cell_layout.addWidget(_label(label))
            if isinstance(default, list):
                widget = QComboBox()
                widget.setEditable(True)
                widget.addItems(default)
                widget.setCurrentText(default[0] if default else "")
            else:
                widget = QLineEdit("" if default is None else str(default))
                widget.setClearButtonEnabled(True)
            widget.setMinimumWidth(130)
            cell_layout.addWidget(widget)
            self.fields[key] = widget
            grid.addWidget(cell, row, col)
        for col in range(columns):
            grid.setColumnStretch(col, 1)
        layout.addLayout(grid)

    def add_model_row(self, layout: QVBoxLayout, label: str, combo: QComboBox):
        row = QHBoxLayout()
        row.addWidget(_label(label))
        row.addStretch(1)
        combo.setMinimumWidth(260)
        row.addWidget(combo)
        layout.addLayout(row)

    def add_actions(self, layout: QVBoxLayout, predict_callback, reset_callback):
        row = QHBoxLayout()
        predict = QPushButton("Run prediction  →")
        predict.setObjectName("PrimaryButton")
        predict.setCursor(Qt.CursorShape.PointingHandCursor)
        predict.clicked.connect(predict_callback)
        reset = QPushButton("Reset example")
        reset.setObjectName("QuietButton")
        reset.setCursor(Qt.CursorShape.PointingHandCursor)
        reset.clicked.connect(reset_callback)
        row.addWidget(predict)
        row.addWidget(reset)
        row.addStretch(1)
        layout.addLayout(row)
        self.predict_button = predict

    def add_form_intro(self, layout: QVBoxLayout, title: str, note: str):
        layout.addWidget(_label(title, "SectionTitle"))
        text = _label(note, "HelpText")
        text.setWordWrap(True)
        layout.addWidget(text)

    def set_result(self, heading: str, body: str, success: bool = True):
        color = "#61d6ab" if success else "#ff8d9b"
        self.result_label.setText(
            f'<span style="color:{color};font-weight:800;font-size:14px">{html.escape(heading)}</span>'
            f'<br><br><span style="color:#c7d2e6">{html.escape(body).replace(chr(10), "<br>")}</span>'
        )

    def reset_result(self):
        self.result_label.setText("Complete the inputs, then select Predict.")
        self.result_label.setStyleSheet("color:#aab8d0;background:transparent;")

    def value(self, key: str) -> str:
        widget = self.fields[key]
        if isinstance(widget, QComboBox):
            return widget.currentText().strip()
        return widget.text().strip()

    def set_value(self, key: str, value: Any):
        widget = self.fields[key]
        text = "" if value is None else str(value)
        if isinstance(widget, QComboBox):
            widget.setCurrentText(text)
        else:
            widget.setText(text)


class RegressionPage(FormPage):
    def __init__(self):
        super().__init__("Regression", "ADR PREDICTION", "Estimate the expected Average Daily Rate for a hotel reservation.", "#83a7ff")
        self.example: dict[str, Any] = {}
        self.model_combo = QComboBox()
        self.add_model_row(self.form_layout, "Model version", self.model_combo)
        self.add_form_intro(self.form_layout, "Booking details", "Enter the reservation details. The saved regression pipeline handles feature preparation and prediction.")
        try:
            from src.inference.predict import EXAMPLE_BOOKING
            self.example = dict(EXAMPLE_BOOKING)
        except Exception:
            self.example = {
                "LeadTime": 30, "ArrivalDateYear": 2016, "ArrivalDateMonth": "July",
                "ArrivalDateWeekNumber": 29, "ArrivalDateDayOfMonth": 15,
                "StaysInWeekendNights": 1, "StaysInWeekNights": 3, "Adults": 2,
                "Children": 0, "Babies": 0, "Meal": "BB", "Country": "PRT",
                "MarketSegment": "Online TA", "DistributionChannel": "TA/TO",
                "IsRepeatedGuest": 0, "PreviousCancellations": 0,
                "PreviousBookingsNotCanceled": 0, "ReservedRoomType": "A",
                "DepositType": "No Deposit", "CustomerType": "Transient", "Agent": "9", "Company": None,
            }
        specs = []
        for key, default in self.example.items():
            if key in CATEGORY_CHOICES:
                choices = CATEGORY_CHOICES[key]
                if default is not None and str(default) not in choices:
                    choices = [str(default)] + choices
                specs.append((key, key.replace("Date", " Date ").replace("Type", " Type ").replace("Segment", " Segment ").replace("Channel", " Channel "), choices))
                self._pending_defaults = getattr(self, "_pending_defaults", {})
                self._pending_defaults[key] = default
            else:
                specs.append((key, key.replace("Date", " Date ").replace("Nights", " Nights ").replace("LeadTime", "Lead Time"), default))
        self.add_field_grid(self.form_layout, specs, columns=2)
        for key, default in getattr(self, "_pending_defaults", {}).items():
            self.set_value(key, default)
        self.add_actions(self.form_layout, self.predict, self.reset)
        try:
            from inference import load_results
            results = load_results()
            self.model_combo.addItem("Use selected default", None)
            for _, row in results.iterrows():
                self.model_combo.addItem(str(row["model_id"]), str(row["model_id"]))
            self.model_combo.setCurrentIndex(0)
        except Exception as exc:
            self.model_combo.addItem("Use selected default", None)
            self.set_result("Model comparison unavailable", str(exc), False)

    def reset(self):
        for key, default in self.example.items():
            self.set_value(key, default)
        self.model_combo.setCurrentIndex(0)
        self.reset_result()

    def _booking(self) -> dict[str, Any]:
        booking: dict[str, Any] = {}
        for key in self.example:
            raw = self.value(key)
            if key in CATEGORY_CHOICES:
                if not raw and key in OPTIONAL_FIELDS:
                    booking[key] = None
                else:
                    booking[key] = raw
            elif key in INTEGER_FIELDS or key in {"Agent", "Company"}:
                booking[key] = _to_int(raw, key, optional=key in OPTIONAL_FIELDS)
            else:
                booking[key] = raw
        return booking

    def predict(self):
        try:
            from inference import predict_regression
            booking = self._booking()
            result = predict_regression(booking, model_id=self.model_combo.currentData())
            prediction = result["predictions"][0]["ADR"]
            metrics = result["recorded_metrics"]
            test_rmse = metrics.get("test_rmse")
            test_text = "not recorded" if test_rmse is None else f"{test_rmse:.4f}"
            message = (
                f"Predicted ADR: {prediction:,.2f}\n"
                f"Model: {result['model_id']}\n"
                f"CV RMSE: {metrics['cv_rmse_mean']:.4f}\n"
                f"CV MAE: {metrics['cv_mae_mean']:.4f}\n"
                f"CV R²: {metrics['cv_r2_mean']:.4f}\n"
                f"Historical test RMSE: {test_text}"
            )
            if result.get("warnings"):
                message += "\nWarnings: " + "; ".join(result["warnings"])
            self.set_result("ADR prediction completed", message)
        except Exception as exc:
            self.set_result("Prediction could not be completed", str(exc), False)


class ClassificationPage(FormPage):
    def __init__(self):
        super().__init__("Classification", "CANCELLATION PREDICTION", "Estimate whether a hotel reservation is likely to be canceled.", "#61d6ab")
        self.example = dict(CLASSIFICATION_EXAMPLE)
        self.model_combo = QComboBox()
        self.add_model_row(self.form_layout, "Model", self.model_combo)
        self.add_form_intro(self.form_layout, "Booking details", "This form collects raw booking fields. The selected fitted classification pipeline applies its own preprocessing.")
        specs = []
        for key, default in self.example.items():
            if key in CATEGORY_CHOICES:
                choices = CATEGORY_CHOICES[key]
                if default is not None and str(default) not in choices:
                    choices = [str(default)] + choices
                specs.append((key, key, choices))
            elif key == "IsRepeatedGuest":
                specs.append((key, "Is repeated guest (0 = No, 1 = Yes)", ["0", "1"]))
            else:
                specs.append((key, key.replace("Date", " Date ").replace("Nights", " Nights "), default))
        self.add_field_grid(self.form_layout, specs, columns=2)
        for key, default in self.example.items():
            self.set_value(key, default)
        self.add_actions(self.form_layout, self.predict, self.reset)
        try:
            from src.classification.service import get_available_models
            available = get_available_models()
            self.model_combo.addItem("Compare all available models", "all")
            for item in available:
                name = item.get("model", "")
                self.model_combo.addItem(name.replace("_", " ").title(), name)
            if not available:
                self.model_combo.setEnabled(False)
                self.predict_button.setEnabled(False)
                self.set_result("No classification models found", "Expected saved model files in artifacts/.", False)
        except Exception as exc:
            self.model_combo.addItem("All available models", "all")
            self.set_result("Classification service unavailable", str(exc), False)

    def reset(self):
        for key, default in self.example.items():
            self.set_value(key, default)
        self.model_combo.setCurrentIndex(0)
        self.reset_result()

    def _booking(self) -> dict[str, Any]:
        booking = {}
        for key, default in self.example.items():
            raw = self.value(key)
            if key in CATEGORY_CHOICES:
                booking[key] = raw if raw else None
            elif key in {"Agent", "Company"}:
                booking[key] = _to_int(raw, key, optional=True)
            elif key in INTEGER_FIELDS:
                booking[key] = _to_int(raw, key)
            else:
                booking[key] = raw
        return booking

    def predict(self):
        try:
            from src.classification.service import predict_new_booking
            booking = self._booking()
            prediction = predict_new_booking(booking, algorithm=self.model_combo.currentData() or "all")
            if isinstance(prediction, dict) and "prediction" in prediction:
                prediction = {prediction.get("model", "selected model"): prediction}
            lines = []
            for name, item in prediction.items():
                label = item.get("label", "Unknown")
                probability = item.get("cancellation_score")
                score = "n/a" if probability is None else f"{probability:.1%}"
                lines.append(f"{name.replace('_', ' ').title()}\n  Result: {label}\n  Cancellation probability: {score}")
            self.set_result("Classification completed", "\n\n".join(lines) if lines else "No model predictions returned.")
        except Exception as exc:
            self.set_result("Prediction could not be completed", str(exc), False)


class ClusteringPage(FormPage):
    def __init__(self):
        super().__init__("Clustering", "BOOKING SEGMENTATION", "Find the segment that best describes a new hotel reservation.", "#c49aff")
        self.form_layout.addWidget(_label("Choose your clustering setup", "SectionTitle"))
        selectors = QGridLayout()
        selectors.setHorizontalSpacing(15)
        selectors.addWidget(_label("Representation"), 0, 0)
        self.representation_combo = QComboBox()
        selectors.addWidget(self.representation_combo, 1, 0)
        selectors.addWidget(_label("Algorithm"), 0, 1)
        self.algorithm_combo = QComboBox()
        selectors.addWidget(self.algorithm_combo, 1, 1)
        selectors.setColumnStretch(0, 1)
        selectors.setColumnStretch(1, 1)
        self.form_layout.addLayout(selectors)
        self.input_intro = _label("Booking details", "SectionTitle")
        self.form_layout.addWidget(self.input_intro)
        self.input_note = _label("The fields below change based on the selected representation.", "HelpText")
        self.input_note.setWordWrap(True)
        self.form_layout.addWidget(self.input_note)
        self.input_grid_host = QWidget()
        self.input_grid = QGridLayout(self.input_grid_host)
        self.input_grid.setContentsMargins(0, 0, 0, 0)
        self.input_grid.setHorizontalSpacing(18)
        self.input_grid.setVerticalSpacing(12)
        self.form_layout.addWidget(self.input_grid_host)
        self.add_actions(self.form_layout, self.predict, self.reset)
        self.cluster_fields: dict[str, QWidget] = {}

        try:
            from src.clustering.service import get_available_models
            saved = get_available_models()
            reps = sorted({item["representation"] for item in saved})
            self.representation_combo.addItems(reps)
            if not reps:
                self.representation_combo.setEnabled(False)
                self.algorithm_combo.setEnabled(False)
                self.predict_button.setEnabled(False)
                self.set_result("No clustering models found", "Expected saved model artifacts in outputs/models/.", False)
            else:
                preferred = reps.index("selected_4") if "selected_4" in reps else 0
                self.representation_combo.setCurrentIndex(preferred)
                self.representation_combo.currentTextChanged.connect(self._representation_changed)
                self._representation_changed(self.representation_combo.currentText())
        except Exception as exc:
            self.representation_combo.setEnabled(False)
            self.algorithm_combo.setEnabled(False)
            self.predict_button.setEnabled(False)
            self.set_result("Clustering service unavailable", str(exc), False)

    def _clear_grid(self):
        while self.input_grid.count():
            item = self.input_grid.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()
        self.cluster_fields.clear()

    def _representation_changed(self, representation: str):
        self._clear_grid()
        try:
            from src.clustering.service import get_available_models
            available = get_available_models(representation=representation)
            self.algorithm_combo.clear()
            self.algorithm_combo.addItem("Compare all available", "all")
            for item in available:
                algorithm = item["algorithm"]
                self.algorithm_combo.addItem(algorithm.title(), algorithm)
            specs = self._specs_for_representation(representation)
            for index, (key, label, default, kind) in enumerate(specs):
                row, col = divmod(index, 2)
                cell = QWidget()
                cell_layout = QVBoxLayout(cell)
                cell_layout.setContentsMargins(0, 0, 0, 0)
                cell_layout.setSpacing(5)
                cell_layout.addWidget(_label(label))
                if kind == "month":
                    widget = QComboBox()
                    widget.addItems(MONTHS)
                    widget.setCurrentText(str(default))
                elif kind == "category":
                    widget = QComboBox()
                    widget.setEditable(True)
                    widget.addItems(CATEGORY_CHOICES.get(key, [str(default)]))
                    widget.setCurrentText(str(default))
                else:
                    widget = QLineEdit(str(default))
                    widget.setClearButtonEnabled(True)
                widget.setMinimumWidth(130)
                self.cluster_fields[key] = widget
                cell_layout.addWidget(widget)
                self.input_grid.addWidget(cell, row, col)
            self.input_note.setText(self._representation_note(representation))
            self.predict_button.setEnabled(bool(available))
            self.reset_result()
        except Exception as exc:
            self.set_result("Unable to load clustering setup", str(exc), False)

    @staticmethod
    def _specs_for_representation(representation: str):
        if representation == "selected_4":
            return [
                ("LeadTime", "Lead time (days)", 30, "number"),
                ("TotalNights", "Total nights", 4, "number"),
                ("TotalGuests", "Total guests", 2, "number"),
                ("ADR", "ADR", 120.0, "number"),
            ]
        if representation == "seasonal_timing":
            return [
                ("LeadTime", "Lead time (days)", 30, "number"),
                ("ArrivalDateYear", "Arrival year", 2017, "number"),
                ("ArrivalDateMonth", "Arrival month", "July", "month"),
                ("ArrivalDateDayOfMonth", "Arrival day", 15, "number"),
            ]
        if representation == "customer_profile":
            return [
                ("LeadTime", "Lead time (days)", 30, "number"),
                ("StaysInWeekendNights", "Weekend nights", 1, "number"),
                ("StaysInWeekNights", "Week nights", 3, "number"),
                ("Adults", "Adults", 2, "number"),
                ("Children", "Children", 0, "number"),
                ("Babies", "Babies", 0, "number"),
                ("ADR", "ADR", 120.0, "number"),
                ("TotalOfSpecialRequests", "Special requests", 0, "number"),
                ("IsRepeatedGuest", "Repeated guest (0/1)", 0, "number"),
                ("PreviousCancellations", "Previous cancellations", 0, "number"),
                ("CustomerType", "Customer type", "Transient", "category"),
                ("MarketSegment", "Market segment", "Online TA", "category"),
            ]
        # mixed_48 uses the fourteen original representation fields; totals/flags are derived here.
        return [
            ("LeadTime", "Lead time (days)", 30, "number"),
            ("StaysInWeekendNights", "Weekend nights", 1, "number"),
            ("StaysInWeekNights", "Week nights", 3, "number"),
            ("Adults", "Adults", 2, "number"),
            ("Children", "Children", 0, "number"),
            ("Babies", "Babies", 0, "number"),
            ("ADR", "ADR", 120.0, "number"),
            ("TotalOfSpecialRequests", "Special requests", 0, "number"),
            ("IsRepeatedGuest", "Repeated guest (0/1)", 0, "number"),
            ("PreviousCancellations", "Previous cancellations", 0, "number"),
            ("ArrivalDateMonth", "Arrival month", "July", "month"),
            ("Meal", "Meal plan", "BB", "category"),
            ("MarketSegment", "Market segment", "Online TA", "category"),
            ("DistributionChannel", "Distribution channel", "TA/TO", "category"),
            ("CustomerType", "Customer type", "Transient", "category"),
            ("ReservedRoomType", "Reserved room type", "A", "category"),
        ]

    @staticmethod
    def _representation_note(representation: str) -> str:
        notes = {
            "selected_4": "Four model features: lead time, total nights, total guests, and ADR.",
            "seasonal_timing": "Enter arrival date and lead time. Booking-month and arrival-month cyclic features are calculated automatically.",
            "customer_profile": "Enter customer and booking details. Total nights, total guests, and profile flags are calculated automatically.",
            "mixed_48": "Enter the original booking details. Total nights, total guests, and binary flags are calculated automatically before the saved encoder runs.",
        }
        return notes.get(representation, "Enter the inputs required by this representation.")

    def _get_text(self, key: str) -> str:
        widget = self.cluster_fields[key]
        if isinstance(widget, QComboBox):
            return widget.currentText().strip()
        return widget.text().strip()

    def _get_number(self, key: str, label: str | None = None, floating: bool = False):
        text = self._get_text(key)
        return _to_float(text, label or key) if floating else _to_int(text, label or key)

    def _build_booking(self) -> dict[str, Any]:
        representation = self.representation_combo.currentText()
        if representation == "selected_4":
            return {
                "LeadTime": self._get_number("LeadTime"),
                "TotalNights": self._get_number("TotalNights"),
                "TotalGuests": self._get_number("TotalGuests"),
                "ADR": self._get_number("ADR", floating=True),
            }
        if representation == "seasonal_timing":
            lead = self._get_number("LeadTime")
            year = self._get_number("ArrivalDateYear")
            day = self._get_number("ArrivalDateDayOfMonth")
            month_name = self._get_text("ArrivalDateMonth")
            try:
                arrival = date(year, MONTHS.index(month_name) + 1, day)
            except (ValueError, IndexError) as exc:
                raise ValueError("Enter a valid arrival date.") from exc
            booking_month = (arrival - timedelta(days=lead)).month
            arrival_month = arrival.month
            return {
                "LeadTime": lead,
                "BookingMonthSin": math.sin(2 * math.pi * (booking_month - 1) / 12),
                "BookingMonthCos": math.cos(2 * math.pi * (booking_month - 1) / 12),
                "ArrivalMonthSin": math.sin(2 * math.pi * (arrival_month - 1) / 12),
                "ArrivalMonthCos": math.cos(2 * math.pi * (arrival_month - 1) / 12),
            }

        lead = self._get_number("LeadTime")
        weekend = self._get_number("StaysInWeekendNights")
        weekdays = self._get_number("StaysInWeekNights")
        adults = self._get_number("Adults")
        children = self._get_number("Children")
        babies = self._get_number("Babies")
        total_nights = weekend + weekdays
        total_guests = adults + children + babies
        if representation == "customer_profile":
            previous_cancellations = self._get_number("PreviousCancellations")
            return {
                "LeadTime": lead,
                "TotalNights": total_nights,
                "TotalGuests": total_guests,
                "ADR": self._get_number("ADR", floating=True),
                "TotalOfSpecialRequests": self._get_number("TotalOfSpecialRequests"),
                "IsRepeatedGuest": self._get_number("IsRepeatedGuest"),
                "HasKids": int(children + babies > 0),
                "HadPreviousCancellation": int(previous_cancellations > 0),
                "CustomerType": self._get_text("CustomerType"),
                "MarketSegment": self._get_text("MarketSegment"),
            }
        previous_cancellations = self._get_number("PreviousCancellations")
        return {
            "LeadTime": lead,
            "TotalNights": total_nights,
            "TotalGuests": total_guests,
            "ADR": self._get_number("ADR", floating=True),
            "TotalOfSpecialRequests": self._get_number("TotalOfSpecialRequests"),
            "IsRepeatedGuest": self._get_number("IsRepeatedGuest"),
            "HasKids": int(children + babies > 0),
            "HadPreviousCancellation": int(previous_cancellations > 0),
            "ArrivalDateMonth": self._get_text("ArrivalDateMonth"),
            "Meal": self._get_text("Meal"),
            "MarketSegment": self._get_text("MarketSegment"),
            "DistributionChannel": self._get_text("DistributionChannel"),
            "CustomerType": self._get_text("CustomerType"),
            "ReservedRoomType": self._get_text("ReservedRoomType"),
        }

    def reset(self):
        representation = self.representation_combo.currentText()
        for key, label, default, kind in self._specs_for_representation(representation):
            widget = self.cluster_fields[key]
            if isinstance(widget, QComboBox):
                widget.setCurrentText(str(default))
            else:
                widget.setText(str(default))
        self.algorithm_combo.setCurrentIndex(0)
        self.reset_result()

    def predict(self):
        try:
            from src.clustering.service import predict_new_booking
            booking = self._build_booking()
            representation = self.representation_combo.currentText()
            algorithm = self.algorithm_combo.currentData() or "all"
            results = predict_new_booking(booking, algorithm=algorithm, representation=representation)
            if isinstance(results, dict) and "cluster" in results:
                results = {results.get("algorithm", "selected model"): results}
            lines = []
            for name, item in results.items():
                line = (
                    f"{name.title()}\n"
                    f"  Cluster: {item.get('cluster')}\n"
                    f"  Segment: {item.get('cluster_name', 'Unnamed cluster')}"
                )
                probabilities = item.get("cluster_probabilities")
                if probabilities:
                    top = sorted(probabilities.items(), key=lambda pair: pair[1], reverse=True)[:3]
                    line += "\n  Cluster probabilities: " + ", ".join(f"{cluster}: {prob:.1%}" for cluster, prob in top)
                profile = item.get("cluster_profile")
                if isinstance(profile, dict) and profile:
                    highlights = []
                    for key in ("LeadTime", "TotalNights", "TotalGuests", "ADR", "Share_Percent"):
                        if key in profile:
                            highlights.append(f"{key}: {profile[key]}")
                    if highlights:
                        line += "\n  Profile: " + " · ".join(highlights)
                lines.append(line)
            self.set_result("Clustering completed", "\n\n".join(lines) if lines else "No cluster predictions returned.")
        except Exception as exc:
            self.set_result("Prediction could not be completed", str(exc), False)


class HotelBookingWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(APP_NAME)
        self.resize(1440, 900)
        self.setMinimumSize(QSize(1120, 760))

        central = QWidget()
        central_layout = QHBoxLayout(central)
        central_layout.setContentsMargins(0, 0, 0, 0)
        central_layout.setSpacing(0)
        self.setCentralWidget(central)

        sidebar = QFrame()
        sidebar.setObjectName("Sidebar")
        sidebar.setFixedWidth(226)
        side = QVBoxLayout(sidebar)
        side.setContentsMargins(17, 22, 17, 18)
        side.setSpacing(9)
        brand = QHBoxLayout()
        mark = QFrame()
        mark.setObjectName("BrandMark")
        mark.setFixedSize(39, 39)
        mark_layout = QVBoxLayout(mark)
        mark_layout.setContentsMargins(0, 0, 0, 0)
        mark_label = QLabel("H")
        mark_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        mark_label.setStyleSheet("font-size:21px;font-weight:900;color:white;background:transparent;")
        mark_layout.addWidget(mark_label)
        words = QVBoxLayout()
        words.addWidget(_label("HOTEL BOOKING", "BrandTitle"))
        words.addWidget(_label("MACHINE LEARNING", "BrandCaption"))
        brand.addWidget(mark)
        brand.addSpacing(9)
        brand.addLayout(words)
        brand.addStretch(1)
        side.addLayout(brand)
        side.addSpacing(32)
        side.addWidget(_label("WORKSPACE", "Eyebrow"))

        self.nav_buttons: dict[str, QPushButton] = {}
        for key, icon, title in [("home", "⌂", "Overview"), ("regression", "↗", "Regression"), ("classification", "◎", "Classification"), ("clustering", "⌘", "Clustering")]:
            button = QPushButton(f"  {icon}     {title}")
            button.setObjectName("NavButton")
            button.setMinimumHeight(43)
            button.setCursor(Qt.CursorShape.PointingHandCursor)
            button.clicked.connect(lambda checked=False, page=key: self.show_page(page))
            self.nav_buttons[key] = button
            side.addWidget(button)
        side.addStretch(1)
        foot, foot_layout = _panel()
        foot_layout.addWidget(_label("LOCAL WORKSPACE", "Eyebrow"))
        foot_layout.addWidget(_label("●  Ready to launch", "StatusDot"))
        foot_hint = _label("Saved models stay on this machine.", "HelpText")
        foot_hint.setWordWrap(True)
        foot_layout.addWidget(foot_hint)
        side.addWidget(foot)

        main = QWidget()
        main_layout = QVBoxLayout(main)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)
        header = QFrame()
        header.setStyleSheet("background:#0b1020;border-bottom:1px solid #202a40;")
        header.setFixedHeight(64)
        header_layout = QHBoxLayout(header)
        header_layout.setContentsMargins(28, 0, 28, 0)
        self.breadcrumb = _label("WORKSPACE  /  OVERVIEW", "Eyebrow")
        header_layout.addWidget(self.breadcrumb)
        header_layout.addStretch(1)
        header_layout.addWidget(_label("●  LOCAL MODELS", "StatusDot"))
        main_layout.addWidget(header)

        self.stack = QStackedWidget()
        self.pages = {
            "home": HomePage(self.show_page),
            "regression": RegressionPage(),
            "classification": ClassificationPage(),
            "clustering": ClusteringPage(),
        }
        for page in self.pages.values():
            self.stack.addWidget(page)
        main_layout.addWidget(self.stack, 1)
        central_layout.addWidget(sidebar)
        central_layout.addWidget(main, 1)
        self.show_page("home")
        self.statusBar().showMessage("Ready · Saved models are used for inference only.")

    def show_page(self, page_name: str):
        self.stack.setCurrentWidget(self.pages[page_name])
        names = {
            "home": "WORKSPACE  /  OVERVIEW",
            "regression": "WORKSPACE  /  REGRESSION",
            "classification": "WORKSPACE  /  CLASSIFICATION",
            "clustering": "WORKSPACE  /  CLUSTERING",
        }
        self.breadcrumb.setText(names[page_name])
        for key, button in self.nav_buttons.items():
            button.setProperty("active", key == page_name)
            button.style().unpolish(button)
            button.style().polish(button)


def main():
    app = QApplication(sys.argv)
    app.setApplicationName(APP_NAME)
    app.setStyle("Fusion")
    app.setStyleSheet(STYLESHEET)
    app.setFont(QFont("Arial", 10))
    window = HotelBookingWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
