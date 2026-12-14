import csv
import os
from pathlib import Path
from tqdm import tqdm


def split_csv(
    input_path: Path,
    output_path: Path,
    chunk_size: int = 100_000
):
    """
    Teilt eine große CSV-Datei speicherschonend in mehrere Chunks.
    Der Fortschritt wird anhand der tatsächlich gelesenen Bytes berechnet.
    """

    input_path = Path(input_path)
    output_path = Path(output_path)

    file_size = os.path.getsize(input_path)

    chunk_number = 1
    row_count = 0
    output_file = None

    try:
        with open(input_path, "rb") as source:

            with tqdm(
                total=file_size,
                unit="B",
                unit_scale=True,
                desc="CSV aufteilen"
            ) as progress:

                # Generator zum zeilenweisen Einlesen und Byte-Zählen
                def read_lines():
                    for raw_line in source:
                        progress.update(len(raw_line))
                        yield raw_line.decode("utf-8-sig")

                reader = csv.reader(
                    read_lines(),
                    delimiter=";"
                )

                # Header einlesen
                header = next(reader, None)

                if header is None:
                    return

                for row in reader:

                    # Neuen Chunk erstellen
                    if row_count == 0:
                        output_file = open(
                            f"{output_path}_{chunk_number}.csv",
                            "w",
                            encoding="utf-8",
                            newline=""
                        )

                        writer = csv.writer(
                            output_file,
                            delimiter=";"
                        )

                        writer.writerow(header)

                    writer.writerow(row)
                    row_count += 1

                    # Chunk-Größe erreicht
                    if row_count >= chunk_size:
                        output_file.close()
                        output_file = None

                        chunk_number += 1
                        row_count = 0

                # Letzten Chunk schließen
                if output_file is not None:
                    output_file.close()
                    output_file = None

    finally:
        if output_file is not None:
            output_file.close()


if __name__ == "__main__":

    PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

    input_path = PROJECT_ROOT / "data" / "TrainingData" / "fullDBLPData_TEST_Full.csv"

    output_path =  PROJECT_ROOT / "data" / "TrainingData" / "DBLP_Test_Set" /"fullDBLPData_TEST_embeddings"

    split_csv(input_path,output_path)