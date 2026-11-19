
from conventional_ML_inference import conventional_ML_inference
from conventional_ML_training import trainModell,evaluateModell, saveReport
from pathlib import Path
from pprint import pprint
from code.Clustering.create_DistMatrix import createDistMatrix

def conventionall_ML_full(name, train_file, test_file, new_model=None):
    model_file = PROJECT_ROOT / "models" / str(name+"_model.pkl")
    report_file = PROJECT_ROOT / "reports+configs" / "reports" / str(name + "_report.json")
    prediction_file = PROJECT_ROOT / "data"/ "PredictedSimilarities" / str(name +"_pred.csv")


    #Training des Modells
    print("Trainiere Modell...")
    if new_model!=None:
        model = trainModell(train_file, model_file, model=new_model)
    else:
        model = trainModell(train_file, model_file)

    #Evaluation auf Test oder Validierungsdaten
    print("Evaluiere Modell...")
    metrics = evaluateModell(model, test_file)
    pprint(metrics)
    saveReport(metrics, report_file, train_file=train_file, test_file=test_file, model=model)

    #Erzeugen von Predictions
    print("Erzeuge Predictions...")
    conventional_ML_inference(model_file,test_file,prediction_file)



    print("Erstelle Distanz Matrizen...")
    distMatrices_file = PROJECT_ROOT / "data" / "DistanzMatrizen" / str(name + "_distMatrices.pkl")
    createDistMatrix(prediction_file, distMatrices_file)





if __name__ == "__main__":
    PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
    model_file = PROJECT_ROOT / "models" / "RF_zbMATH.pkl"
    train_file = PROJECT_ROOT / "data" / "TrainingData" / "zbMATH_TRAIN.csv"

    test_file = PROJECT_ROOT / "data" / "TrainingData" / "zbMATH_VAL.csv"
    report_file = PROJECT_ROOT / "reports+configs" / "reports" / "RF_zbMATH_VAL.json"

    conventionall_ML_full("zbMath-1911",train_file, test_file )