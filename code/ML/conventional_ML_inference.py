
from pathlib import Path
import joblib
import pandas as pd


from constants import METADATA_COLUMNS

from sklearn.metrics import classification_report, confusion_matrix

from conventional_ML_training import trainModell,evaluateModell


def conventional_ML_inference(model_file, input_file, output_file, print_evaluation=False, returnEvaluation = True):

    model = joblib.load(model_file)

    df = pd.read_csv(input_file,sep=",")



    metadata = df[METADATA_COLUMNS+["position_1","position_2"]].copy()

    X = df.drop(columns=METADATA_COLUMNS)
    y_true = df["label"]





    #y_pred = model.predict(X)
    y_pred = model.predict_proba(X)[:, 1]

    results = metadata.copy()
    results["label"] = y_true
    results["prediction"] = y_pred


    results.to_csv(output_file, index=False)


    if print_evaluation:
        printEvaluation(y_true,y_pred)

    if returnEvaluation:
        metrics = evaluateModell(model, input_file)
        return metrics



def printEvaluation(y_true,y_pred):
    print("Classification Report:")
    print(classification_report(y_true, y_pred))

    print("Confusion Matrix:")
    print(confusion_matrix(y_true, y_pred))



if __name__ == "__main__":


    PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

    input_data = PROJECT_ROOT / "data" / "TrainingData" / "zbMATH_TEST.csv"

    model_file =  PROJECT_ROOT / "models" / "RandomForrest_1_18_07_26-22_32.pkl"

    output_file  = PROJECT_ROOT / "data" / "PredictedSimilarities" / "zbMATH_TEST_pred_RF.csv"

    conventional_ML_inference(model_file, input_data,output_file)

