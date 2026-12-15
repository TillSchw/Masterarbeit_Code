from pathlib import Path
import csv
import pandas as pd


def convert_csv_files_to_comma():
    #Generiert mit Hilfe von ChatGPT

    PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
    data_path = PROJECT_ROOT / "data" / "TrainingData"

    for csv_file in data_path.glob("*.csv"):
        try:
            # Einen kleinen Teil der Datei zum Erkennen des Trennzeichens lesen
            with csv_file.open("r", encoding="utf-8", newline="") as f:
                sample = f.read(8192)

            try:
                dialect = csv.Sniffer().sniff(sample, delimiters=",;")
                separator = dialect.delimiter
            except csv.Error:
                print(f"Trennzeichen konnte nicht erkannt werden: {csv_file.name}")
                continue

            print(f"{csv_file.name}: erkanntes Trennzeichen = '{separator}'")

            # Datei bereits im gewünschten Format?
            if separator == ",":
                print(f"  → bereits korrekt, keine Änderung")
                continue

            # CSV mit erkanntem Separator einlesen
            df = pd.read_csv(csv_file, sep=separator)

            # Mit Komma unter demselben Namen speichern
            df.to_csv(csv_file, sep=",", index=False)

            print(f"  → erfolgreich nach ',' konvertiert")

        except Exception as e:
            print(f"Fehler bei {csv_file.name}: {e}")


if __name__ == "__main__":
    convert_csv_files_to_comma()