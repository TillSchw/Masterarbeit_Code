from pyparsing import results

from code.ML.ML_evaluation import calculateMetrics

from pathlib import Path
from conventional_ML_runMultiple import save_metrics_to_csv

import pandas as pd

def createReportFromMetrics(pred_file):

    print(pred_file)
    df = pd.read_csv(pred_file)


    y_true = df["label"]
    y_pred = df["prediction"]

    results = calculateMetrics(y_true, y_pred)
    return results

if __name__ == "__main__":
    PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


    datasets = {"RF_DBLP_TEST_DBLP_TRAIN": {"Modell": "DBLP_Train_RF" , "Testdatensatz": "DBLP_Test" ,
                                            "pred_file": PROJECT_ROOT / "data" / "PredictedSimilarities"/ "DBLP_DBLP_train_full_RF.csv"  },
                "RF_DBLP_TEST_Arnetminer_TRAIN": {"Modell": "Arnetminer_Train_RF", "Testdatensatz": "DBLP_Test",
                                                  "pred_file": PROJECT_ROOT / "data" / "PredictedSimilarities"/ "DBLP_Arnetminer_train_full_RF.csv" },
                "RF_DBLP_TEST_KISTI_TRAIN": {"Modell": "KISTI_Train_RF", "Testdatensatz": "DBLP_Test",
                                             "pred_file": PROJECT_ROOT / "data" / "PredictedSimilarities"/ "DBLP_KISTI_train_full_RF.csv"},
                "RF_DBLP_TEST_PubMed_TRAIN": {"Modell": "PubMed_Train_RF", "Testdatensatz": "DBLP_Test",
                                              "pred_file": PROJECT_ROOT / "data" / "PredictedSimilarities"/ "DBLP_PubMed_train_full_RF.csv"},
                "RF_DBLP_TEST_QIAN_TRAIN": {"Modell": "QIAN_Train_RF", "Testdatensatz": "DBLP_Test",
                                            "pred_file": PROJECT_ROOT / "data" / "PredictedSimilarities"/ "DBLP_QIAN_train_full_RF.csv"},
                "RF_DBLP_TEST_zbMATH_TRAIN": {"Modell": "zbMATH_Train_RF", "Testdatensatz": "DBLP_Test",
                                              "pred_file": PROJECT_ROOT / "data" / "PredictedSimilarities"/ "DBLP_zbMATH_train_full_RF.csv"},


                "NN_DBLP_TEST_DBLP_TRAIN": {"Modell": "DBLP_Train_NN", "Testdatensatz": "DBLP_Test",
                                            "pred_file": PROJECT_ROOT / "data" / "PredictedSimilarities"/"NN_Predicted_Similarities"/"DBLP_test_DBLP_train_full_NN.csv"},
                "NN_DBLP_TEST_Arnetminer_TRAIN": {"Modell": "Arnetminer_Train_NN", "Testdatensatz": "DBLP_Test",
                                                  "pred_file": PROJECT_ROOT / "data" / "PredictedSimilarities"/"NN_Predicted_Similarities"/"DBLP_test_Arnetminer_train_full_NN.csv"},
                "NN_DBLP_TEST_KISTI_TRAIN": {"Modell": "KISTI_Train_NN", "Testdatensatz": "DBLP_Test",
                                             "pred_file": PROJECT_ROOT / "data" / "PredictedSimilarities"/"NN_Predicted_Similarities"/"DBLP_test_KISTI_train_full_NN.csv"},
                "NN_DBLP_TEST_PubMed_TRAIN": {"Modell": "PubMed_Train_NN", "Testdatensatz": "DBLP_Test",
                                              "pred_file": PROJECT_ROOT / "data" / "PredictedSimilarities"/"NN_Predicted_Similarities"/"DBLP_test_PubMed_train_full_NN.csv"},
                "NN_DBLP_TEST_QIAN_TRAIN": {"Modell": "QIAN_Train_NN", "Testdatensatz": "DBLP_Test",
                                            "pred_file": PROJECT_ROOT / "data" / "PredictedSimilarities"/"NN_Predicted_Similarities"/"DBLP_test_QIAN_train_full_NN.csv"},
                "NN_DBLP_TEST_zbMATH_TRAIN": {"Modell": "zbMATH_Train_NN", "Testdatensatz": "DBLP_Test",
                                              "pred_file": PROJECT_ROOT / "data" / "PredictedSimilarities"/"NN_Predicted_Similarities"/"DBLP_test_zbMATH_train_full_NN.csv"}
     }
    for dataset in datasets:
        datasets[dataset]["Metriken"] = createReportFromMetrics(datasets[dataset]["pred_file"])
    save_metrics_to_csv(datasets, output_file="../../../results/resultsFinal/ALL_DBLP_RF_AND_NN.csv")