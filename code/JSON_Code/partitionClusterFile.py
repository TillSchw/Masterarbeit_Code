#Problem: 80 Tausend Cluster auf einmal sind irgendwie zu viel(Programm hält nach einiger Zeit an)
#=>Datei wird aufgeteilt

#2 Programme
#1. Input Test/Train Partition =>Diese nochmal unterteilen, sodass jeder Teil unter 10K Einträge hat

import json
from pathlib import Path

#Code mit ChatGPT erzeugt
def split_blocks(input_path: str|Path, output_path: str|Path, max_entries: int = 5000) -> None:
    """
    Liest eine JSON-Datei mit train_blocks, test_blocks und validation_blocks
    und teilt jeden Block in möglichst gleich große Teilblöcke auf.

    Beispiel:
        train_blocks: [1, 2, 3, ..., 12000]

    wird zu:
        train_blocks_1: [1, ..., 4000]
        train_blocks_2: [4001, ..., 8000]
        train_blocks_3: [8001, ..., 12000]

    Args:
        input_path: Pfad zur Eingabe-JSON-Datei.
        output_path: Pfad zur Ausgabe-JSON-Datei.
        max_entries: Maximale Anzahl an Einträgen pro neuem Block.
    """
    input_path = Path(input_path)
    output_path = Path(output_path)

    with input_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    result = {}

    for block_name in ["train_blocks", "test_blocks", "validation_blocks"]:
        blocks = data.get(block_name, [])

        if not blocks:
            result[block_name] = []
            continue

        # Kleinste Anzahl an Teilblöcken, sodass jeder <= max_entries ist
        num_chunks = (len(blocks) + max_entries - 1) // max_entries

        # Gleichmäßige Verteilung:
        # z.B. 12001 Einträge / 3 Blöcke -> 4001, 4000, 4000
        base_size = len(blocks) // num_chunks
        remainder = len(blocks) % num_chunks

        start = 0

        for i in range(num_chunks):
            chunk_size = base_size + (1 if i < remainder else 0)
            end = start + chunk_size

            result[f"{block_name}_{i }"] = blocks[start:end]
            #result[f"{block_name}_{i + 1}"] = blocks[start:end]# Hier Starten die Blöcke ab 1

            start = end

    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=4)

#1. Nimmt als Input die Informationen aus dem letzten Programm und splitet die Clusterdatei entsprechend















def create_block_files(
    blocks_path: str | Path,
    data_path: str | Path,
    output_path: str | Path
) -> None:
    """
    Erstellt für jeden Block der blocks_path eine eigene JSON-Datei.

    Die Werte innerhalb eines Blocks sind Keys der zweiten JSON-Datei.
    Nur die Einträge mit diesen Keys werden in die jeweilige Ausgabedatei
    übernommen.

    Args:
        blocks_path: Pfad zur JSON-Datei mit den Blöcken.
        data_path: Pfad zur JSON-Datei mit den vollständigen Daten.
        output_path: Präfix/Pfad für die erzeugten Dateien.

        Beispiel:
            output_path = "data/output_test"

        erzeugt z.B.:
            data/output_test_train_blocks_1.json
            data/output_test_train_blocks_2.json
            data/output_test_test_blocks_1.json
    """

    blocks_path = Path(blocks_path)
    data_path = Path(data_path)
    output_path = Path(output_path)

    # Blöcke laden
    with blocks_path.open("r", encoding="utf-8") as f:
        blocks = json.load(f)

    # Vollständige Daten laden
    with data_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    # Ausgabe-Verzeichnis erstellen
    output_path.parent.mkdir(parents=True, exist_ok=True)

    for block_name, keys in blocks.items():

        # Daten für diesen Block auswählen
        block_data = {}

        for key in keys:
            if key in data:
                block_data[key] = data[key]
            else:
                print(
                    f"Warnung: Key '{key}' aus '{block_name}' "
                    f"wurde in der zweiten JSON-Datei nicht gefunden."
                )

        # Dateiname erzeugen
        block_output_path = output_path.parent / (
            f"{output_path.name}_{block_name}.json"
        )

        # Datei schreiben
        with block_output_path.open("w", encoding="utf-8") as f:
            json.dump(
                block_data,
                f,
                ensure_ascii=False,
                indent=4
            )

        print(
            f"Erstellt: {block_output_path} "
            f"({len(block_data)} Einträge)"
        )

if __name__ == "__main__":
    PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

    """
    partition_name = "DBLPfullPartition.json"
    partition_path = PROJECT_ROOT /"data"/"TrainTestValidationPartitions"/partition_name"""


    partition_name_2 = "DBLPfullPartition_SPLIT_5000.json"
    partition_path_2 = PROJECT_ROOT /"data"/"TrainTestValidationPartitions"/partition_name_2

    """ 
    split_blocks(partition_path, partition_path_2)"""


    cluster_file_Name = "dblp_cluster_full_final.json"
    cluster_file_path = PROJECT_ROOT /"data"/"NewJSONFormatData"/cluster_file_Name


    outputName = "dblpFullCluster"
    outputPath = PROJECT_ROOT /"data"/"NewJSONFormatData"/"dblpFullCluster"
    create_block_files(partition_path_2, cluster_file_path, outputPath)