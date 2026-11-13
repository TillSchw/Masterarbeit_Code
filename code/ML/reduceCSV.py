import pandas as pd
import sys

from pathlib import Path





def reduce_csv(input_file, output_file, seed=42):
    """
    Reduziert eine CSV-Datei auf 10 % der Datenzeilen.
    Die Kopfzeile bleibt erhalten.

    Args:
        input_file: Pfad zur Eingabe-CSV
        output_file: Pfad zur Ausgabe-CSV
        seed: Seed für reproduzierbare Zufallsauswahl
    """
    df = pd.read_csv(input_file)

    # Zufällig 10 % der Zeilen auswählen
    df_sampled = df.sample(frac=0.1, random_state=seed)

    # CSV speichern
    df_sampled.to_csv(output_file, index=False)

    print(f"Ursprüngliche Zeilen: {len(df)}")
    print(f"Verbleibende Zeilen: {len(df_sampled)}")


def balance_csv(input_file, output_file, frac=0.1,
                label_ratio=None, seed=42):
    """
    Reduziert eine CSV-Datei auf einen bestimmten Anteil
    und balanciert die Daten anhand der Spalte 'label'.

    Args:
        input_file: Eingabe-CSV
        output_file: Ausgabe-CSV
        frac: Anteil der zu behaltenden Daten (0.1 = 10 %)
        label_ratio: Gewünschtes Label-Verhältnis,
                     z.B. {0: 0.7, 1: 0.3}
        seed: Seed für reproduzierbare Zufallsauswahl
    """

    if not 0 < frac <= 1:
        raise ValueError("frac muss zwischen 0 und 1 liegen.")

    df = pd.read_csv(input_file)

    if label_ratio is None:
        # Keine Gewichtung: einfache Zufallsauswahl
        result = df.sample(frac=frac, random_state=seed)
    else:
        if "label" not in df.columns:
            raise ValueError("CSV enthält keine Spalte 'label'.")

        if not abs(sum(label_ratio.values()) - 1.0) < 1e-9:
            raise ValueError("Die Werte von label_ratio müssen sich zu 1 summieren.")

        total_samples = round(len(df) * frac)
        samples = []

        for label, ratio in label_ratio.items():
            n_samples = round(total_samples * ratio)

            label_df = df[df["label"] == label]

            if len(label_df) < n_samples:
                raise ValueError(
                    f"Nicht genügend Daten für Label {label}: "
                    f"{len(label_df)} vorhanden, {n_samples} benötigt."
                )

            samples.append(
                label_df.sample(n=n_samples, random_state=seed)
            )

        result = pd.concat(samples)

    # Ursprüngliche Reihenfolge wiederherstellen
    result = result.sort_index()

    result.to_csv(output_file, index=False)

    print(f"Ursprüngliche Zeilen: {len(df)}")
    print(f"Verbleibende Zeilen: {len(result)}")
    print("\nLabel-Verteilung:")
    print(result["label"].value_counts(normalize=True)
          if "label" in result.columns else "Keine Label-Spalte")

    return result


if __name__ == "__main__":
    pass
    PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent



    if len(sys.argv) >= 3:
        inputFile = PROJECT_ROOT / "data" / "TrainingData" / sys.argv[1]
        outputfile = PROJECT_ROOT / "data" / "TrainingData" / sys.argv[2]
        if len(sys.argv) >= 6:
            balance_csv(inputFile,outputfile,frac=float(sys.argv[3]),label_ratio= {
                0: float(sys.argv[4]),
                1: float((sys.argv[5]))
            } ) #
        elif len(sys.argv) >= 4:
            balance_csv(inputFile,outputfile,frac=float(sys.argv[3]))
        else:
            balance_csv(inputFile, outputfile)



        """python
balance_csv(
    input_file="training_data.csv",
    output_file="training_data_balanced.csv",
    frac=0.2,
    label_ratio={
        0: 0.7,
        1: 0.3
    },
    seed=42
)"""