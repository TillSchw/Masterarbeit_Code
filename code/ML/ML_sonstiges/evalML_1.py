from pathlib import Path

import pandas as pd
import numpy as np

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    brier_score_loss,
    log_loss,
)


def evaluate_predictions(csvfile: str, threshold: float = 0.5) -> dict:
    """
    Wertet ML-Vorhersagen aus einer CSV-Datei aus.

    Erwartete Spalten:
        - prediction: Vorhersagewahrscheinlichkeit im Bereich [0, 1]
        - label: tatsächliches binäres Label (0 oder 1)

    Args:
        csvfile: Name der CSV-Datei im Verzeichnis
                 data/PredictedSimilarities/
        threshold: Schwellenwert für binäre Vorhersagen.

    Returns:
        Dictionary mit den berechneten Metriken.
    """

    # ---------------------------------------------------------
    # 1. Datei laden
    # ---------------------------------------------------------
    PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
    data_path = PROJECT_ROOT / "data" / "PredictedSimilarities" / csvfile

    df = pd.read_csv(data_path)

    # ---------------------------------------------------------
    # 2. Eingabedaten überprüfen
    # ---------------------------------------------------------
    required_columns = {"prediction", "label"}

    missing_columns = required_columns - set(df.columns)
    if missing_columns:
        raise ValueError(
            f"Fehlende Spalten in der CSV-Datei: {missing_columns}"
        )

    df = df[["prediction", "label"]].dropna()

    predictions = df["prediction"].astype(float)
    labels = df["label"].astype(int)

    if not predictions.between(0, 1).all():
        raise ValueError(
            "Die Werte in 'prediction' müssen zwischen 0 und 1 liegen."
        )

    if not labels.isin([0, 1]).all():
        raise ValueError(
            "Die Werte in 'label' müssen 0 oder 1 sein."
        )

    # ---------------------------------------------------------
    # 3. Klassenverteilung
    # ---------------------------------------------------------
    n_total = len(labels)
    n_positive = int((labels == 1).sum())
    n_negative = int((labels == 0).sum())

    positive_ratio = n_positive / n_total
    negative_ratio = n_negative / n_total

    # ---------------------------------------------------------
    # 4. Threshold-basierte Vorhersagen
    # ---------------------------------------------------------
    predicted_labels = (predictions >= threshold).astype(int)

    # ---------------------------------------------------------
    # 5. Globale Metriken
    # ---------------------------------------------------------
    accuracy = accuracy_score(labels, predicted_labels)

    precision = precision_score(
        labels,
        predicted_labels,
        zero_division=0
    )

    recall = recall_score(
        labels,
        predicted_labels,
        zero_division=0
    )

    f1 = f1_score(
        labels,
        predicted_labels,
        zero_division=0
    )

    brier = brier_score_loss(labels, predictions)

    # Log Loss benötigt Werte strikt innerhalb von (0, 1)
    predictions_clipped = np.clip(predictions, 1e-15, 1 - 1e-15)
    logloss = log_loss(labels, predictions_clipped)

    # ROC-AUC und PR-AUC sind nur sinnvoll, wenn beide Klassen vorhanden sind
    if labels.nunique() == 2:
        roc_auc = roc_auc_score(labels, predictions)
        pr_auc = average_precision_score(labels, predictions)
    else:
        roc_auc = np.nan
        pr_auc = np.nan

    # ---------------------------------------------------------
    # 6. Confusion Matrix
    # ---------------------------------------------------------
    tn, fp, fn, tp = confusion_matrix(
        labels,
        predicted_labels,
        labels=[0, 1]
    ).ravel()

    # ---------------------------------------------------------
    # 7. Metriken getrennt nach tatsächlichem Label
    # ---------------------------------------------------------

    # Tatsächliche negative Beispiele (label = 0)
    negative_predictions = predictions[labels == 0]

    # Tatsächliche positive Beispiele (label = 1)
    positive_predictions = predictions[labels == 1]

    label_0_metrics = {
        "count": len(negative_predictions),
        "mean_prediction": negative_predictions.mean(),
        "median_prediction": negative_predictions.median(),
        "std_prediction": negative_predictions.std(),
        "min_prediction": negative_predictions.min(),
        "max_prediction": negative_predictions.max(),
        "predicted_positive_rate": (
            (negative_predictions >= threshold).mean()
        ),
        "predicted_negative_rate": (
            (negative_predictions < threshold).mean()
        ),
    }

    label_1_metrics = {
        "count": len(positive_predictions),
        "mean_prediction": positive_predictions.mean(),
        "median_prediction": positive_predictions.median(),
        "std_prediction": positive_predictions.std(),
        "min_prediction": positive_predictions.min(),
        "max_prediction": positive_predictions.max(),
        "predicted_positive_rate": (
            (positive_predictions >= threshold).mean()
        ),
        "predicted_negative_rate": (
            (positive_predictions < threshold).mean()
        ),
    }

    # ---------------------------------------------------------
    # 8. Ergebnisse zusammenstellen
    # ---------------------------------------------------------
    results = {
        "n_samples": n_total,

        "class_distribution": {
            "label_0": n_negative,
            "label_1": n_positive,
            "label_0_ratio": negative_ratio,
            "label_1_ratio": positive_ratio,
        },

        "threshold": threshold,

        "global_metrics": {
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "roc_auc": roc_auc,
            "pr_auc": pr_auc,
            "brier_score": brier,
            "log_loss": logloss,
        },

        "confusion_matrix": {
            "true_negative": int(tn),
            "false_positive": int(fp),
            "false_negative": int(fn),
            "true_positive": int(tp),
        },

        "by_true_label": {
            "label_0": label_0_metrics,
            "label_1": label_1_metrics,
        },
    }

    # ---------------------------------------------------------
    # 9. Ergebnisse ausgeben
    # ---------------------------------------------------------
    print(f"\nDatei: {csvfile}")
    print(f"Anzahl Samples: {n_total}")

    print("\n--- Klassenverteilung ---")
    print(
        f"Label 0: {n_negative} ({negative_ratio:.2%})"
    )
    print(
        f"Label 1: {n_positive} ({positive_ratio:.2%})"
    )

    print("\n--- Globale Metriken ---")
    print(f"Accuracy:    {accuracy:.4f}")
    print(f"Precision:   {precision:.4f}")
    print(f"Recall:      {recall:.4f}")
    print(f"F1:          {f1:.4f}")
    print(f"ROC-AUC:     {roc_auc:.4f}")
    print(f"PR-AUC:      {pr_auc:.4f}")
    print(f"Brier Score: {brier:.4f}")
    print(f"Log Loss:    {logloss:.4f}")

    print("\n--- Confusion Matrix ---")
    print(f"TN: {tn}")
    print(f"FP: {fp}")
    print(f"FN: {fn}")
    print(f"TP: {tp}")

    print("\n--- Tatsächliches Label = 0 ---")
    for key, value in label_0_metrics.items():
        print(f"{key}: {value:.4f}" if isinstance(value, float) else f"{key}: {value}")

    print("\n--- Tatsächliches Label = 1 ---")
    for key, value in label_1_metrics.items():
        print(f"{key}: {value:.4f}" if isinstance(value, float) else f"{key}: {value}")

    return results

results = evaluate_predictions("pred6_2007.csv")