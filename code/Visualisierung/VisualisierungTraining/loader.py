import json
import os


def load_json(filename):

    with open(filename, "r", encoding="utf-8") as f:
        data = json.load(f)

    performance = data["trained_models_performance"]

    values = sorted(
        performance.values(),
        key=lambda x: x["epoch"]
    )

    history = {
        "name": os.path.basename(filename),
        "epochs": [],
        "metrics": {}
    }

    for epoch_data in values:

        history["epochs"].append(epoch_data["epoch"])

        for metric, value in epoch_data["results"].items():

            if metric not in history["metrics"]:
                history["metrics"][metric] = []

            history["metrics"][metric].append(value)

    return history