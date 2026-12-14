
from pathlib import Path
import json
import csv

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent



def get_json_statistics(filename):


    with open(filename, "r", encoding="utf-8") as file:
        data = json.load(file)

    number_of_blocks = len(data)

    number_of_clusters = sum(
        len(block.get("Clusters", []))
        for block in data.values()
    )

    number_of_records = sum(
        len(block.get("OriginalBlock", []))
        for block in data.values()
    )
    number_of_records_pairs = sum(
        len(block.get("OriginalBlock", [])) ** 2
        for block in data.values()
    )


    number_of_positive_pairs = sum(
        len(cluster.get("authorship_Records", [])) ** 2
        for block in data.values()
        for cluster in block.get("Clusters", [])
    )

    number_of_negative_pairs = number_of_records_pairs - number_of_positive_pairs

    negative_positive_ratio = (
        number_of_negative_pairs / number_of_positive_pairs
        if number_of_positive_pairs > 0
        else None
    )

    return {
        "Blöcke": number_of_blocks,
        "Anzahl Cluster": number_of_clusters,
        "Anzahl Records": number_of_records,
        "Anzahl positiver Paare": number_of_positive_pairs,
        "Anzahl aller Paare": number_of_records_pairs,
        "Anzahl negativer Paare": number_of_negative_pairs,
        "Verhältnis Negativ/Positiv": negative_positive_ratio
    }




def export_statistics_to_csv(data, filename):


    if not data:
        return

    fieldnames = ["Datensatz"] + list(next(iter(data.values())).keys())

    with open(filename, "w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames, delimiter=";")

        writer.writeheader()

        for dataset, statistics in data.items():
            row = {"Datensatz": dataset, **statistics}
            writer.writerow(row)





if __name__ == "__main__":

    name_clusters = {"DBLP": PROJECT_ROOT / "data" / "NewJSONFormatData" / "dblp_cluster_full_final.json",
     "Arnetminer": PROJECT_ROOT / "data" / "NewJSONFormatData" / "Arnetminer_Clusters.json",
     "KISTI": PROJECT_ROOT / "data" / "NewJSONFormatData" / "kisti_Cluster.json",
     "PubMed": PROJECT_ROOT / "data" / "NewJSONFormatData" / "PubMed_Clusters.json",
     "QIAN": PROJECT_ROOT / "data" / "NewJSONFormatData" / "QIAN_Clusters.json",
     "zbMATH": PROJECT_ROOT / "data" / "NewJSONFormatData" / "zbMATH_Clusters.json"}



    statistics = {}
    for name in name_clusters:
        print(name)
        statistics[name] =  get_json_statistics(name_clusters[name])


    outputfile = PROJECT_ROOT/"results"/"Infos_Datensätze.csv"
    export_statistics_to_csv(statistics, outputfile)
