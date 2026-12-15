import json
import sys
from pathlib import Path
# Problem: Nicht alle Paper werden tatsächlich verwendet, aber für alle wird ein Embedding erstellt=>Verschwendete Zeit
#Lösung zu der Paper Datei das Attribut "used_Papers" hinzufügem
# #Gibt es eine Stelle wo über alle Paper drüber iteriert wird? Weil es jetzt in einer Reihe mit den anderen Papern steht
#Alternative: Erstelle neue Datei, die nicht über die nicht verwendeten Paper verfügt

#Teile des Codes mit ChatGPT erzeugt

def countUsedPapers(paper_file,cluster_file):
    # Erste JSON-Datei einlesen
    with open(paper_file, "r", encoding="utf-8") as f:
        data1 = json.load(f)

    # Dictionary erstellen: Alle Keys zunächst auf False setzen
    isPaper_used = {key: False for key in data1}

    # Zweite JSON-Datei einlesen
    with open(cluster_file, "r", encoding="utf-8") as f:
        data2 = json.load(f)

    # Alle OriginalBlocks durchlaufen
    for block in data2.values():
        for paper in block.get("OriginalBlock", []):
            paper_id = paper.get("paper_id")

            # Wenn die paper_id im Dictionary existiert, auf True setzen
            if paper_id in isPaper_used:
                isPaper_used[paper_id] = True

    # Anzahl True und False zählen
    true_count = sum(1 for value in isPaper_used.values() if value is True)
    false_count = sum(1 for value in isPaper_used.values() if value is False)

    # Ergebnisse ausgeben
    print(f"Anzahl True:  {true_count}")
    print(f"Anzahl False: {false_count}")
    print(f"Gesamt:       {len(isPaper_used)}")
    return isPaper_used


def get_used_papers(paper_file, cluster_file):
    # Paper-Datei einlesen
    with open(paper_file, "r", encoding="utf-8") as f:
        papers = json.load(f)

    # Cluster-Datei einlesen
    with open(cluster_file, "r", encoding="utf-8") as f:
        clusters = json.load(f)

    # Dictionary erstellen: Alle Paper zunächst auf False setzen
    result = {paper_id: False for paper_id in papers}

    # Alle OriginalBlocks durchlaufen
    for block in clusters.values():
        for paper in block.get("OriginalBlock", []):
            paper_id = str(paper.get("paper_id"))

            if paper_id in result:
                result[paper_id] = True

    return result


def add_used_papers(paper_file, cluster_file):
    # Dictionary mit True/False-Werten erstellen
    used_dict = get_used_papers(paper_file, cluster_file)

    # Alle Paper mit True herausfiltern
    used_papers = [
        paper_id
        for paper_id, used in used_dict.items()
        if used
    ]

    # Paper-Datei erneut einlesen
    with open(paper_file, "r", encoding="utf-8") as f:
        papers = json.load(f)

    # Neuen Eintrag hinzufügen
    papers["used_Papers"] = used_papers

    # Paper-Datei überschreiben
    with open(paper_file, "w", encoding="utf-8") as f:
        json.dump(papers, f, indent=4, ensure_ascii=False)

    # Statistiken ausgeben
    true_count = sum(used_dict.values())
    false_count = len(used_dict) - true_count

    print(f"Used Papers (True): {true_count}")
    print(f"Unused Papers (False): {false_count}")
    print(f"Total Papers: {len(used_dict)}")

    return papers


def create_trimmed_papers(paper_file, cluster_file, trimmed_Papers_file):
    # Dictionary mit True/False-Werten erstellen
    used_dict = get_used_papers(paper_file, cluster_file)

    # Paper-Datei einlesen
    with open(paper_file, "r", encoding="utf-8") as f:
        papers = json.load(f)

    # Nur verwendete Paper übernehmen
    trimmed_papers = {
        paper_id: paper_data
        for paper_id, paper_data in papers.items()
        if paper_id in used_dict and used_dict[paper_id]
    }

    # Neue JSON-Datei erstellen
    with open(trimmed_Papers_file, "w", encoding="utf-8") as f:
        json.dump(trimmed_papers, f, indent=4, ensure_ascii=False)

    print(f"Ursprüngliche Paper: {len(used_dict)}")
    print(f"Verwendete Paper: {len(trimmed_papers)}")
    print(f"Entfernte Paper: {len(used_dict) - len(trimmed_papers)}")
    print(f"Neue Datei erstellt: {trimmed_Papers_file}")

    return trimmed_papers



if __name__ == "__main__":
    PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
    if len(sys.argv) >= 3:
        if sys.argv[1] == "0":
            countUsedPapers( PROJECT_ROOT/"data"/"NewJSONFormatData"/sys.argv[2], PROJECT_ROOT/"data"/"NewJSONFormatData"/sys.argv[3])
        if sys.argv[1] == "2":
            add_used_papers( PROJECT_ROOT/"data"/"NewJSONFormatData"/sys.argv[2], PROJECT_ROOT/"data"/"NewJSONFormatData"/sys.argv[3])

        if sys.argv[1] == "3":
            create_trimmed_papers( PROJECT_ROOT/"data"/"NewJSONFormatData"/sys.argv[2], PROJECT_ROOT/"data"/"NewJSONFormatData"/sys.argv[3],PROJECT_ROOT/"data"/"NewJSONFormatData"/sys.argv[4])



    else:

        #file1 ist für Papers file2 für Cluster
        paper_file = PROJECT_ROOT /"data"/"NewJSONFormatData"/"PubMed_Papers.json"
        cluster_file = PROJECT_ROOT /"data"/"NewJSONFormatData"/"PubMed_Clusters.json"
        trimmed_paper_file = PROJECT_ROOT /"data"/"NewJSONFormatData"/"PubMed_Papers_trimmed.json"
        create_trimmed_papers(paper_file,cluster_file,trimmed_paper_file)