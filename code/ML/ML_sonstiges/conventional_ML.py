#Konventionelles ML um Datenqualität, etc. zu überprüfen
import pickle

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score
from pathlib import Path
from datetime import datetime
import json
import sys





def trainModell_RandomForrest(name, train_file, test_file):


    now = datetime.now()
    timestamp = now.strftime("%d_%m_%y-%H_%M")
    #Training
    df = pd.read_csv(train_file)

    X_train = df.drop(["Block","paperID_1", "paperID_2", "cluster_1", "cluster_2","equal_cluster","label"], axis=1)
    y_train = df["label"]                # target label



    #Test
    #Training


    df = pd.read_csv(test_file)

    X_test = df.drop(["Block","paperID_1", "paperID_2", "cluster_1", "cluster_2","equal_cluster","label"], axis=1)
    y_test = df["label"]                # target label





    print("Name: ", name)
    print("Train size:", X_train.shape)
    print("Test size:", X_test.shape)

    # 4. Create Random Forest model
    """model = RandomForestClassifier(
        n_estimators=100,   # number of trees
        random_state=42
    )""" # Wird EXTREM Groß

    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=20,
        min_samples_leaf=5,
        max_leaf_nodes=500,
        random_state=42,
        n_jobs=-1
    )

    # 5. Train model
    model.fit(X_train, y_train)

    # 6. Predict on test data
    y_pred = model.predict(X_test)

    # Predicted probabilities
    y_pred_prob = model.predict_proba(X_test)

    # Probability for class 1 (positive class)
    y_pred_prob_class1 = y_pred_prob[:, 1]




    # 7. Evaluate
    accuracy = accuracy_score(y_test, y_pred)
    print("Accuracy:", accuracy)

    print("\nDetailed report:")
    print(classification_report(y_test, y_pred))

    report = classification_report(y_test, y_pred, output_dict=True)
    for class_label in report:
        if class_label not in ["accuracy", "macro avg", "weighted avg"]:
            print(f"Accuracy Klasse {class_label}: {report[class_label]['recall']:.4f}")



    report_name = name+"_"+timestamp+"_report.json"
    with open(PROJECT_ROOT/"reports+configs"/"reports"/report_name, "w") as f:
        json.dump(report, f, indent=4)


    #AUC-ROC Score
    # AUC-ROC
    auc_roc = roc_auc_score(y_test, y_pred_prob_class1)
    print(f"AUC-ROC: {auc_roc:.4f}")




    #Modell abspeichern
    name_model = name +"_"+ timestamp +".pkl"

    with open(PROJECT_ROOT/"models"/name_model, "wb") as f:
        pickle.dump(model, f)

    print("-"*40)

if __name__ == "__main__":
    PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
    train_file = PROJECT_ROOT / "data" / "TrainingData" / "kisti_full_TRAIN.csv"
    test_file = PROJECT_ROOT / "data" / "TrainingData" / "kisti_full_VAL.csv"

    name = "RandomForrest_2"


    if len(sys.argv) >= 4:
        name = sys.argv[1]
        train_file = PROJECT_ROOT / "data" / "TrainingData" / sys.argv[2]
        test_file = PROJECT_ROOT / "data" / "TrainingData" / sys.argv[3]

        trainModell_RandomForrest(name,train_file,test_file)