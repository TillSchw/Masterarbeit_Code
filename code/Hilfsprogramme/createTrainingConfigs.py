#Problem: Mehrere Trainingsconfig mit fast dem gleichen Aufbau sollen erstellt werden
#
# Lösung: eine Model Config wird erstellt und hier vervielfältigt und mit jeweils anderen Werten ausgestattet
#
#
#
# #


import json
import copy
from pathlib import Path





def createTrainingConfigs1(config_model, output_dir, variations):
    #Teile des Codes mit ChatGPT erzeugt
    #Modell Config (JSON File) wird eingelesen
    with open(config_model, "r", encoding="utf-8") as file:
        model_config = json.load(file)




    # Ausgabeordner erstellen, falls er noch nicht existiert
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Dateinamen ohne .json-Endung
    config_name = config_model.stem

    for variant in variations:

        # Erstelle eine Kopie der ursprünglichen Konfiguration
        new_config = copy.deepcopy(model_config)

        # Passe die spezifizierten Attribute an
        for attribute, value in variations[variant].items():
            new_config[attribute] = value

        # Erstelle den neuen Dateinamen
        new_filename = output_dir / f"{config_name}_{variant}.json"

        # Speichere die neue Konfiguration
        with open(new_filename, "w", encoding="utf-8") as file:
            json.dump(new_config, file, indent=4, ensure_ascii=False)




def createTrainingConfigs(config_model: Path, output_dir: Path, datasets: list):

    # Originalkonfiguration laden
    with open(config_model, "r", encoding="utf-8") as file:
        model_config = json.load(file)

    # Ausgabeordner erstellen
    output_dir.mkdir(parents=True, exist_ok=True)

    for dataset in datasets:

        # Kopie der Originalkonfiguration erstellen
        new_config = copy.deepcopy(model_config)

        # XYZ durch den jeweiligen Dataset-Namen ersetzen
        new_config["config_name"] = f"config_{dataset}_mediumNN"
        new_config["path_trainData"] = f"data/TrainingData/{dataset}_TRAIN_scaled.csv"
        new_config["path_validationData"] = f"data/TrainingData/{dataset}_VAL_scaled.csv"
        new_config["path_testData"] = f"data/TrainingData/{dataset}_TEST_scaled.csv"

        # Neue Datei speichern
        output_file = output_dir / f"{config_model.stem}_{dataset}.json"

        with open(output_file, "w", encoding="utf-8") as file:
            json.dump(new_config, file, indent=4, ensure_ascii=False)




if __name__ == "__main__":
    PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
    config_file = PROJECT_ROOT / "reports+configs" / "configs" / "config_mediumNN_model.json"

    """
    variations = {
        "zbMATH": {
            "path_trainData": "data/TrainingData/zbMATH_TRAIN_scaled.csv",
            "path_validationData": "data/TrainingData/zbMATH_VAL_scaled.csv",
            "path_testData": "data/TrainingData/zbMATH_TEST_scaled.csv"
        }
        ,
        "PubMed": {
            "path_trainData": "data/TrainingData/PubMed_TRAIN_scaled.csv",
            "path_validationData": "data/TrainingData/PubMed_VAL_scaled.csv",
            "path_testData": "data/TrainingData/PubMed_TEST_scaled.csv"
        }

    }"""


    #createTrainingConfigs1(config_file,PROJECT_ROOT / "reports+configs" / "configs", variations)
    datasets = {"zbMATH", "PubMed", "Aminer", "Arnetminer", "INSPIRE", "KISTI", "PubMed", "QIAN"  }
    createTrainingConfigs(config_file,PROJECT_ROOT / "reports+configs" / "configs", datasets)