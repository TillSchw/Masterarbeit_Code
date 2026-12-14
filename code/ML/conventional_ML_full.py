
from conventional_ML_inference import conventional_ML_inference
from conventional_ML_training import trainModell,evaluateModell, saveReport
from pathlib import Path
from pprint import pprint
from code.Clustering.create_DistMatrix import createDistMatrix

def conventionall_ML_full(name, train_file, test_file, new_model=None):
    model_file = PROJECT_ROOT / "models" /"RF_Modells" /str(name+"_model.pkl")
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

    basis_name = "DBLP"
    model_file = PROJECT_ROOT / "models" / str("RF_"+basis_name+".pkl")
    """train_file = PROJECT_ROOT / "data" / "TrainingData" / str(basis_name+"_TRAIN.csv")

    test_file = PROJECT_ROOT / "data" / "TrainingData" / str(basis_name+"_TEST.csv")"""
    report_file = PROJECT_ROOT / "reports+configs" / "reports" / str("RF_"+basis_name+"_test.json")
    train_file = PROJECT_ROOT / "data" / "TrainingData" /  "fullDBLPData_TRAIN_SMALL_embeddings.csv"
    test_file = PROJECT_ROOT / "data" / "TrainingData" / "DBLP_Test_Set" / "fullDBLPData_TEST_embeddings_1.csv"
    """train_file =  PROJECT_ROOT / "data" / "TrainingData" / "PubMed_TRAIN.csv"
    test_file = PROJECT_ROOT / "data" / "TrainingData" / "PubMed_TEST.csv"
    """

    conventionall_ML_full(basis_name,train_file, test_file )