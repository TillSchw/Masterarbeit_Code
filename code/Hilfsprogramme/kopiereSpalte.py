import pandas as pd
import sys
from pathlib import Path


def kopiereSpalte(file1, file2, file3):


    # Dateien laden
    df1 = pd.read_csv(file1)
    df2 = pd.read_csv(file2)

    # Spalten für die Zuordnung
    key_columns = [
        "Block",
        "paperID_1",
        "paperID_2",
        "position_1",
        "position_2"
    ]

    # Eindeutigkeit in der Quelldatei prüfen
    assert not df1.duplicated(key_columns).any(), \
        "Fehler: Doppelte Schlüssel-Kombinationen in datei1.csv!"

    # Vorhandene Spalte ggf. entfernen, damit keine Duplikate entstehen
    df2 = df2.drop(columns=["specter_similarity"], errors="ignore")

    # specter_similarity anhand der fünf Schlüsselspalten übertragen
    df2 = df2.merge(
        df1[key_columns + ["specter_similarity"]],
        on=key_columns,
        how="left",
        validate="many_to_one",
        indicator=True
    )

    # Zuordnungen überprüfen
    matched = (df2["_merge"] == "both").sum()
    unmatched = (df2["_merge"] == "left_only").sum()

    print(f"Erfolgreich zugeordnet: {matched}")
    print(f"Ohne Zuordnung: {unmatched}")
    print(f"Gesamtzahl Zeilen: {len(df2)}")

    # Hilfsspalte entfernen
    df2 = df2.drop(columns=["_merge"])

    # Ergebnis speichern
    df2.to_csv(file3, index=False)


if __name__ == "__main__":
    PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
    file1 = PROJECT_ROOT / "data" / "TrainingData" / sys.argv[1]
    file2 = PROJECT_ROOT / "data" / "TrainingData" / sys.argv[2]
    kopiereSpalte(file1,file2,file2)
