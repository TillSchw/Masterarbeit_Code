import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_curve, auc, roc_auc_score, precision_recall_curve, average_precision_score
import sys
from pathlib import Path


def plot_roc_curve(csv_file):

    # CSV-Datei laden
    df = pd.read_csv(csv_file)

    # Zu entfernende Spalten
    columns_to_drop = [
        "Block",
        "paperID_1",
        "paperID_2",
        "cluster_1",
        "cluster_2",
        "equal_cluster",
        "label"
    ]

    # Features und Label definieren
    X = df.drop(columns=columns_to_drop)
    y = df["label"]

    # Train-Test-Split (80 % Training, 20 % Test)
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    # Random Forest initialisieren
    model = RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        n_jobs=-1
    )

    # Modell trainieren
    model.fit(X_train, y_train)

    # Vorhersage der Klassenwahrscheinlichkeiten
    y_scores = model.predict_proba(X_test)[:, 1]

    # ROC-Kurve berechnen
    fpr, tpr, thresholds = roc_curve(y_test, y_scores)

    # AUC berechnen
    roc_auc = auc(fpr, tpr)

    # ROC-Kurve plotten
    plt.figure(figsize=(8, 6))

    plt.plot(
        fpr,
        tpr,
        color="darkorange",
        linewidth=2,
        label=f"Random Forest (AUC = {roc_auc:.3f})"
    )

    # Zufallsklassifikator als Referenz
    plt.plot(
        [0, 1],
        [0, 1],
        color="navy",
        linestyle="--",
        linewidth=1.5,
        label="Random Classifier (AUC = 0.500)"
    )

    plt.xlabel("False Positive Rate", fontsize=12)
    plt.ylabel("True Positive Rate", fontsize=12)
    plt.title("ROC Curve - Random Forest", fontsize=14)

    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])

    plt.legend(loc="lower right", fontsize=10)
    plt.grid(alpha=0.3)

    plt.tight_layout()

    # Grafik speichern
    plt.savefig(
        "roc_curve.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()

    print(f"ROC-AUC: {roc_auc:.4f}")

    return model, roc_auc







def plot_classification_curves(csv_file):

    # CSV-Datei laden
    df = pd.read_csv(csv_file)

    # Zu entfernende Spalten
    columns_to_drop = [
        "Block",
        "paperID_1",
        "paperID_2",
        "cluster_1",
        "cluster_2",
        "equal_cluster",
        "label"
    ]

    # Features und Label definieren
    X = df.drop(columns=columns_to_drop)
    y = df["label"]

    # Train-Test-Split (80/20)
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    # Random Forest initialisieren
    model = RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        n_jobs=-1
    )

    # Modell trainieren
    model.fit(X_train, y_train)

    # Wahrscheinlichkeiten der positiven Klasse
    positive_class_index = list(model.classes_).index(1)
    y_scores = model.predict_proba(X_test)[:, positive_class_index]

    # ==========================================
    # ROC-Kurve
    # ==========================================

    fpr, tpr, roc_thresholds = roc_curve(
        y_test,
        y_scores,
        pos_label=1
    )

    roc_auc = auc(fpr, tpr)

    plt.figure(figsize=(8, 6))

    plt.plot(
        fpr,
        tpr,
        color="darkorange",
        linewidth=2,
        label=f"Random Forest (AUC = {roc_auc:.3f})"
    )

    plt.plot(
        [0, 1],
        [0, 1],
        color="navy",
        linestyle="--",
        label="Random Classifier"
    )

    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve - Random Forest")
    plt.legend(loc="lower right")
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig("roc_curve.png", dpi=300, bbox_inches="tight")
    plt.savefig("roc_curve.pdf", bbox_inches="tight")
    plt.show()

    # ==========================================
    # Precision-Recall-Kurve
    # ==========================================

    precision, recall, pr_thresholds = precision_recall_curve(
        y_test,
        y_scores,
        pos_label=1
    )

    average_precision = average_precision_score(
        y_test,
        y_scores,
        pos_label=1
    )

    # Baseline entspricht dem Anteil positiver Fälle
    baseline = (y_test == 1).mean()

    plt.figure(figsize=(8, 6))

    plt.plot(
        recall,
        precision,
        color="darkgreen",
        linewidth=2,
        label=f"Random Forest (AP = {average_precision:.3f})"
    )

    plt.axhline(
        y=baseline,
        color="navy",
        linestyle="--",
        label=f"Baseline (Positive Rate = {baseline:.3f})"
    )

    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curve - Random Forest")

    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])

    plt.legend(loc="lower left")
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig("pr_curve.png", dpi=300, bbox_inches="tight")
    plt.savefig("pr_curve.pdf", bbox_inches="tight")
    plt.show()

    # ==========================================
    # Ergebnisse ausgeben
    # ==========================================

    print(f"ROC-AUC: {roc_auc:.4f}")
    print(f"Average Precision: {average_precision:.4f}")
    print(f"Positive Rate: {baseline:.4f}")

    return model, roc_auc, average_precision

















if __name__ == "__main__":

    PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent
    data_file = PROJECT_ROOT / "data" / "TrainingData" / "zbMATH_TRAIN.csv"

    # Beispielaufruf
    if len(sys.argv) > 1:
        config_file = sys.argv[1]


    else:
        #pass
        #model, auc_score = plot_roc_curve(data_file)
        plot_classification_curves(data_file)