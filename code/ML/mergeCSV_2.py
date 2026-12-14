import pandas as pd
from tqdm import tqdm
from pathlib import Path

import pandas as pd
from tqdm import tqdm


def filter_csv_by_keys(
    input_file: str,
    reference_file: str,
    output_file: str
):
    """
    Übernimmt aus input_file nur die Zeilen, deren Kombination
    aus key_columns auch in reference_file vorhanden ist.

    Args:
        input_file: Pfad zur ersten CSV-Datei.
        reference_file: Pfad zur zweiten CSV-Datei.
        output_file: Pfad zur Ausgabe-CSV-Datei.
    """

    key_columns = [
        "Block",
        "paperID_1",
        "paperID_2",
        "position_1",
        "position_2"
    ]

    # CSV-Dateien einlesen
    df_input = pd.read_csv(input_file)
    df_reference = pd.read_csv(reference_file)

    # Prüfen, ob alle benötigten Spalten vorhanden sind
    for column in key_columns:
        if column not in df_input.columns:
            raise ValueError(f"Spalte '{column}' fehlt in {input_file}")

        if column not in df_reference.columns:
            raise ValueError(f"Spalte '{column}' fehlt in {reference_file}")

    # Schlüssel der Referenzdatei als Set speichern
    reference_keys = set(
        df_reference[key_columns].itertuples(
            index=False,
            name=None
        )
    )

    # Zeilen der ersten Datei überprüfen
    matching_indices = []

    for index, row in tqdm(
        df_input[key_columns].iterrows(),
        total=len(df_input),
        desc="Vergleiche CSV-Dateien"
    ):
        key = tuple(row)

        if key in reference_keys:
            matching_indices.append(index)

    # Passende Zeilen übernehmen
    result = df_input.loc[matching_indices]

    # Ergebnis speichern
    result.to_csv(output_file, index=False)

    print(f"Fertig! {len(result)} von {len(df_input)} Zeilen übernommen.")
    print(f"Ausgabedatei: {output_file}")


if __name__ == "__main__":

    PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

    #file1 = PROJECT_ROOT / "data" / "TrainingData" / "fullDBLPData_TEST_Full.csv"

    #file2 =  PROJECT_ROOT / "data" / "TrainingData" / "fullDBLPData_TEST_Full_scaled_embeddings.csv"

    #output_file = PROJECT_ROOT / "data" / "TrainingData" / "fullDBLPData_TEST_Full_embeddings.csv"

    file1 = PROJECT_ROOT / "data" / "TrainingData" / "fullDBLPData_TRAIN_Full_balanced.csv"

    file2 =  PROJECT_ROOT / "data" / "TrainingData" / "fullDBLPData_TRAIN_SMALL_balanced_scaled_embeddings.csv"

    output_file = PROJECT_ROOT / "data" / "TrainingData" / "fullDBLPData_TRAIN_SMALL_embeddings.csv"
    filter_csv_by_keys(file1,file2,output_file)