from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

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
    roc_curve,
    precision_recall_curve,
)


def evaluate_predictions(
    csvfile: str,
    threshold: float = 0.5,
    show_plots: bool = True,
):
    """
    Auswertung von ML-Vorhersagen aus einer CSV-Datei.

    Erwartete Spalten:
        prediction : Vorhersagewahrscheinlichkeit im Bereich [0, 1]
        label      : tatsächliches binäres Label (0 oder 1)

    Args:
        csvfile:
            Name der CSV-Datei im Verzeichnis
            data/PredictedSimilarities/

        threshold:
            Threshold für die Umwandlung der Prediction
            in eine binäre Vorhersage.

        show_plots:
            Wenn True, werden die Analyseplots angezeigt.

    Returns:
        dict mit den wichtigsten Ergebnissen.
    """

    # =========================================================
    # 1. Datei laden
    # =========================================================

    PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
    data_path = (
        PROJECT_ROOT
        / "data"
        / "PredictedSimilarities"
        / csvfile
    )

    df = pd.read_csv(data_path)

    # =========================================================
    # 2. Daten überprüfen
    # =========================================================

    required_columns = {"prediction", "label"}

    missing_columns = required_columns - set(df.columns)

    if missing_columns:
        raise ValueError(
            f"Fehlende Spalten in der CSV-Datei: "
            f"{missing_columns}"
        )

    df = df[["prediction", "label"]].dropna()

    predictions = df["prediction"].astype(float)
    labels = df["label"].astype(int)

    if not predictions.between(0, 1).all():
        raise ValueError(
            "Alle Werte in 'prediction' müssen zwischen "
            "0 und 1 liegen."
        )

    if not labels.isin([0, 1]).all():
        raise ValueError(
            "Alle Werte in 'label' müssen 0 oder 1 sein."
        )

    if not 0 < threshold < 1:
        raise ValueError(
            "Der Threshold muss zwischen 0 und 1 liegen."
        )

    # =========================================================
    # 3. Klassenverteilung
    # =========================================================

    n_total = len(labels)

    n_negative = int((labels == 0).sum())
    n_positive = int((labels == 1).sum())

    negative_ratio = n_negative / n_total
    positive_ratio = n_positive / n_total

    # =========================================================
    # 4. Binäre Prediction anhand des Thresholds
    # =========================================================

    predicted_labels = (
        predictions >= threshold
    ).astype(int)

    # =========================================================
    # 5. Globale Metriken
    # =========================================================

    accuracy = accuracy_score(
        labels,
        predicted_labels
    )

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

    brier = brier_score_loss(
        labels,
        predictions
    )

    # Log Loss benötigt Werte strikt innerhalb von (0, 1)
    predictions_clipped = np.clip(
        predictions,
        1e-15,
        1 - 1e-15
    )

    logloss = log_loss(
        labels,
        predictions_clipped
    )

    # =========================================================
    # 6. ROC-AUC und PR-AUC
    # =========================================================

    if labels.nunique() == 2:

        roc_auc = roc_auc_score(
            labels,
            predictions
        )

        pr_auc = average_precision_score(
            labels,
            predictions
        )

    else:

        roc_auc = np.nan
        pr_auc = np.nan

    # =========================================================
    # 7. Confusion Matrix
    # =========================================================

    tn, fp, fn, tp = confusion_matrix(
        labels,
        predicted_labels,
        labels=[0, 1]
    ).ravel()

    # =========================================================
    # 8. Prediction-Verteilung nach tatsächlichem Label
    # =========================================================

    predictions_label_0 = predictions[
        labels == 0
    ]

    predictions_label_1 = predictions[
        labels == 1
    ]

    label_0_metrics = {
        "count": len(predictions_label_0),
        "mean_prediction": predictions_label_0.mean(),
        "median_prediction": predictions_label_0.median(),
        "std_prediction": predictions_label_0.std(),
        "min_prediction": predictions_label_0.min(),
        "max_prediction": predictions_label_0.max(),

        # Anteil der tatsächlichen Negativen,
        # die fälschlicherweise als positiv klassifiziert werden
        "false_positive_rate": (
            predictions_label_0 >= threshold
        ).mean(),

        # Anteil der tatsächlichen Negativen,
        # die korrekt als negativ erkannt werden
        "true_negative_rate": (
            predictions_label_0 < threshold
        ).mean(),
    }

    label_1_metrics = {
        "count": len(predictions_label_1),
        "mean_prediction": predictions_label_1.mean(),
        "median_prediction": predictions_label_1.median(),
        "std_prediction": predictions_label_1.std(),
        "min_prediction": predictions_label_1.min(),
        "max_prediction": predictions_label_1.max(),

        # Anteil der tatsächlichen Positiven,
        # die korrekt als positiv klassifiziert werden
        "true_positive_rate": (
            predictions_label_1 >= threshold
        ).mean(),

        # Anteil der tatsächlichen Positiven,
        # die fälschlicherweise als negativ klassifiziert werden
        "false_negative_rate": (
            predictions_label_1 < threshold
        ).mean(),
    }

    # =========================================================
    # 9. Threshold-Analyse
    # =========================================================

    threshold_results = []

    thresholds = np.linspace(
        0.01,
        0.99,
        99
    )

    for current_threshold in thresholds:

        current_predictions = (
            predictions >= current_threshold
        ).astype(int)

        threshold_results.append({
            "threshold": current_threshold,

            "accuracy": accuracy_score(
                labels,
                current_predictions
            ),

            "precision": precision_score(
                labels,
                current_predictions,
                zero_division=0
            ),

            "recall": recall_score(
                labels,
                current_predictions,
                zero_division=0
            ),

            "f1": f1_score(
                labels,
                current_predictions,
                zero_division=0
            ),
        })

    threshold_df = pd.DataFrame(
        threshold_results
    )

    # =========================================================
    # 10. Ergebnisse ausgeben
    # =========================================================

    print("\n" + "=" * 60)
    print("ML EVALUATION")
    print("=" * 60)

    print(f"\nDatei: {csvfile}")
    print(f"Anzahl Samples: {n_total}")

    print("\n--- Klassenverteilung ---")

    print(
        f"Label 0: {n_negative} "
        f"({negative_ratio:.2%})"
    )

    print(
        f"Label 1: {n_positive} "
        f"({positive_ratio:.2%})"
    )

    print("\n--- Globale Metriken ---")

    print(f"Threshold:    {threshold:.2f}")
    print(f"Accuracy:     {accuracy:.4f}")
    print(f"Precision:    {precision:.4f}")
    print(f"Recall:       {recall:.4f}")
    print(f"F1:           {f1:.4f}")
    print(f"ROC-AUC:      {roc_auc:.4f}")
    print(f"PR-AUC:       {pr_auc:.4f}")
    print(f"Brier Score:  {brier:.4f}")
    print(f"Log Loss:     {logloss:.4f}")

    print("\n--- Confusion Matrix ---")

    print(f"True Negative:  {tn}")
    print(f"False Positive: {fp}")
    print(f"False Negative: {fn}")
    print(f"True Positive:  {tp}")

    print("\n--- Tatsächliches Label = 0 ---")

    print(
        f"Anzahl:              "
        f"{label_0_metrics['count']}"
    )

    print(
        f"Mean Prediction:     "
        f"{label_0_metrics['mean_prediction']:.4f}"
    )

    print(
        f"Median Prediction:   "
        f"{label_0_metrics['median_prediction']:.4f}"
    )

    print(
        f"False Positive Rate:  "
        f"{label_0_metrics['false_positive_rate']:.2%}"
    )

    print(
        f"True Negative Rate:   "
        f"{label_0_metrics['true_negative_rate']:.2%}"
    )

    print("\n--- Tatsächliches Label = 1 ---")

    print(
        f"Anzahl:              "
        f"{label_1_metrics['count']}"
    )

    print(
        f"Mean Prediction:     "
        f"{label_1_metrics['mean_prediction']:.4f}"
    )

    print(
        f"Median Prediction:   "
        f"{label_1_metrics['median_prediction']:.4f}"
    )

    print(
        f"True Positive Rate:   "
        f"{label_1_metrics['true_positive_rate']:.2%}"
    )

    print(
        f"False Negative Rate:  "
        f"{label_1_metrics['false_negative_rate']:.2%}"
    )

    # =========================================================
    # 11. Threshold-Tabelle
    # =========================================================

    print("\n--- Threshold-Analyse ---")

    print(
        threshold_df[
            threshold_df["threshold"].isin(
                [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
            )
        ].to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}"
        )
    )

    # =========================================================
    # 12. Plots
    # =========================================================

    if show_plots:

        sns.set_style("whitegrid")

        fig, axes = plt.subplots(
            2,
            2,
            figsize=(14, 10)
        )

        # -----------------------------------------------------
        # Plot 1: Prediction-Verteilung
        # -----------------------------------------------------

        ax = axes[0, 0]

        sns.histplot(
            predictions_label_0,
            bins=30,
            stat="density",
            kde=True,
            color="tab:blue",
            alpha=0.45,
            label="Label = 0",
            ax=ax
        )

        sns.histplot(
            predictions_label_1,
            bins=30,
            stat="density",
            kde=True,
            color="tab:red",
            alpha=0.45,
            label="Label = 1",
            ax=ax
        )

        ax.axvline(
            threshold,
            color="black",
            linestyle="--",
            label=f"Threshold = {threshold}"
        )

        ax.set_title(
            "Verteilung der Predictions nach Label"
        )

        ax.set_xlabel("Prediction")
        ax.set_ylabel("Density")
        ax.legend()

        # -----------------------------------------------------
        # Plot 2: Boxplot
        # -----------------------------------------------------

        ax = axes[0, 1]

        plot_df = df.copy()

        plot_df["label"] = plot_df["label"].map({
            0: "Label = 0",
            1: "Label = 1"
        })

        sns.boxplot(
            data=plot_df,
            x="label",
            y="prediction",
            hue="label",
            palette={
                "Label = 0": "tab:blue",
                "Label = 1": "tab:red"
            },
            legend=False,
            ax=ax
        )

        ax.axhline(
            threshold,
            color="black",
            linestyle="--",
            label=f"Threshold = {threshold}"
        )

        ax.set_title(
            "Prediction-Verteilung nach tatsächlichem Label"
        )

        ax.set_xlabel("")
        ax.set_ylabel("Prediction")
        ax.legend()

        # -----------------------------------------------------
        # Plot 3: ROC-Kurve
        # -----------------------------------------------------

        ax = axes[1, 0]

        if labels.nunique() == 2:

            fpr, tpr, _ = roc_curve(
                labels,
                predictions
            )

            ax.plot(
                fpr,
                tpr,
                color="tab:blue",
                linewidth=2,
                label=f"ROC-AUC = {roc_auc:.4f}"
            )

            ax.plot(
                [0, 1],
                [0, 1],
                linestyle="--",
                color="gray",
                label="Random Classifier"
            )

            ax.set_title("ROC-Kurve")
            ax.set_xlabel("False Positive Rate")
            ax.set_ylabel("True Positive Rate")
            ax.legend()

        else:

            ax.text(
                0.5,
                0.5,
                "ROC-Kurve nicht verfügbar:\n"
                "nur eine Klasse vorhanden",
                ha="center",
                va="center"
            )

        # -----------------------------------------------------
        # Plot 4: Precision-Recall-Kurve
        # -----------------------------------------------------

        ax = axes[1, 1]

        if labels.nunique() == 2:

            precision_curve, recall_curve, _ = (
                precision_recall_curve(
                    labels,
                    predictions
                )
            )

            ax.plot(
                recall_curve,
                precision_curve,
                color="tab:green",
                linewidth=2,
                label=f"PR-AUC = {pr_auc:.4f}"
            )

            ax.axhline(
                positive_ratio,
                linestyle="--",
                color="gray",
                label=(
                    f"Baseline = {positive_ratio:.4f}"
                )
            )

            ax.set_title(
                "Precision-Recall-Kurve"
            )

            ax.set_xlabel("Recall")
            ax.set_ylabel("Precision")
            ax.legend()

        else:

            ax.text(
                0.5,
                0.5,
                "PR-Kurve nicht verfügbar:\n"
                "nur eine Klasse vorhanden",
                ha="center",
                va="center"
            )

        plt.suptitle(
            f"ML Evaluation: {csvfile}",
            fontsize=16
        )

        plt.tight_layout()

        plt.show()

        # =====================================================
        # 13. Separater Threshold-Plot
        # =====================================================

        plt.figure(
            figsize=(10, 6)
        )

        plt.plot(
            threshold_df["threshold"],
            threshold_df["precision"],
            label="Precision",
            linewidth=2
        )

        plt.plot(
            threshold_df["threshold"],
            threshold_df["recall"],
            label="Recall",
            linewidth=2
        )

        plt.plot(
            threshold_df["threshold"],
            threshold_df["f1"],
            label="F1",
            linewidth=2
        )

        plt.plot(
            threshold_df["threshold"],
            threshold_df["accuracy"],
            label="Accuracy",
            linewidth=2,
            linestyle="--"
        )

        plt.axvline(
            threshold,
            color="black",
            linestyle=":",
            label=f"Gewählter Threshold = {threshold}"
        )

        plt.xlabel("Threshold")
        plt.ylabel("Score")

        plt.title(
            "Metriken abhängig vom Threshold"
        )

        plt.xlim(0, 1)
        plt.ylim(0, 1.05)

        plt.legend()
        plt.tight_layout()
        plt.show()

    # =========================================================
    # 14. Ergebnisse zurückgeben
    # =========================================================

    return {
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

        "threshold_analysis": threshold_df,
    }

results = evaluate_predictions("pred6_2007.csv")