import pandas as pd
from tqdm import tqdm
import os
from pathlib import Path

def combine_csv_files(file_list, output_file):
    # Code mit ChatGPT erzeugt
    """
    Führt mehrere CSV-Dateien zu einer Datei zusammen.

    :param file_list: Liste mit den Namen/Pfaden der CSV-Dateien
    :param output_file: Name/Pfad der Outputdatei
    """

    dataframes = []

    # Fortschrittsanzeige
    for file in tqdm(file_list, desc="CSV-Dateien zusammenführen", unit="Datei"):

        if not os.path.exists(file):
            print(f"\nDatei nicht gefunden: {file}")
            continue

        try:
            df = pd.read_csv(file)
            dataframes.append(df)

        except Exception as e:
            print(f"\nFehler beim Lesen von {file}: {e}")

    if not dataframes:
        print("Keine CSV-Dateien konnten verarbeitet werden.")
        return

    # Alle DataFrames zusammenführen
    combined_df = pd.concat(dataframes, ignore_index=True)

    # Output speichern
    combined_df.to_csv(output_file, index=False, encoding="utf-8-sig")

    print(f"\nZusammenführung abgeschlossen. Output gespeichert unter: {output_file}")



if __name__ == "__main__":
    PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

    csv_files = [
         PROJECT_ROOT / "data" / "PredictedSimilarities" /
                         "DBLP_Test_Pred" / f"DBLP_test_{x}_DBLP_train_pred.csv"
        for x in range(1, 207)]

    outputfile = PROJECT_ROOT / "data" / "PredictedSimilarities" / "DBLP_test_full_DBLP_train.csv"
    combine_csv_files(csv_files,outputfile )