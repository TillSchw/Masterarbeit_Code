import torch
from torch import nn



from MyNeuralNetwork import Model
from MyNeuralNetwork import train
from MyNeuralNetwork import test
from MyNeuralNetwork import test_more_metrics
from MyNeuralNetwork import saveModelCheckpoint

from CSVDataSet import CSVDataset

from datetime import datetime

from torch.utils.data import DataLoader

from pathlib import Path
import json

import sys

#Hier werden die verschiedenen Bestandteile zusammengeführt um das Modell zu trainieren









def trainNeuralNetwork(config_file):
    

    #Abgeleitete Daten
    #Namen/Ordner für Modelle (jeweils+Timestamp)
    now = datetime.now()
    timestamp = now.strftime("%d_%m_%y-%H_%M")
    print("timestamp: " , timestamp)

    PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

    with open(config_file, "r") as file:
        config_data = json.load(file)


    Path(PROJECT_ROOT/"models"/str( config_data["config_name"] +"_"+ timestamp)).mkdir(parents=True, exist_ok=True)



    train_dataset  = CSVDataset(PROJECT_ROOT / config_data["path_trainData"])
    val_dataset = CSVDataset(PROJECT_ROOT / config_data["path_validationData"])

    train_dataloader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    val_dataloader = DataLoader(val_dataset, batch_size=32)


    if config_data.get("uses_TestData", False):
        test_dataset = CSVDataset(PROJECT_ROOT / config_data["path_testData"])
        test_dataloader = DataLoader(test_dataset, batch_size=32)


    for X, y, idx in val_dataloader:
        print(f"Shape of X [N, C, H, W]: {X.shape}")
        print(f"Shape of y: {y.shape} {y.dtype}")
        break

    device = torch.accelerator.current_accelerator().type if torch.accelerator.is_available() else "cpu"
    print(f"Using {device} device")


    if config_data.get("specifies_structure", False) == False:
        print("Using Standard Neuronal Net Configuration")
        model = Model(input_dim=X.shape[1]).to(device)

    else:
        print("Using specified Architecture from Configuration")
        model = Model(input_dim=X.shape[1],description=config_data["structure_description"]).to(device)

    print(model)



    loss_fn = nn.BCEWithLogitsLoss() #Binäre Klassifikation/ Ist True oder False

    learning_rate = config_data.get("learning_rate", 1e-3) #Wenn learning_rate nicht in config_data wird der zweite Wert zurückgegeben
    print("Learning Rate: ", learning_rate)
    #optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)  #weight_decay=1e-4 )
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    #epochs = config_data["number_epochs"]
    epochs = config_data.get("number_epochs", 25)


    config_data["trained_models_performance"] =  {}

    max_epochs_without_improvement  = config_data.get("earlyStopping_numberEpochs", 5)
    epochs_without_improvement = max_epochs_without_improvement
    max_value = 0
    epoch_with_max_value = 0


    for t in range(epochs):
        print(f"Epoch {t+1}\n-------------------------------")
        train(train_dataloader, model, loss_fn, optimizer)
        #testResult = test(test_dataloader, model, loss_fn)
        testResult_val = test_more_metrics(val_dataloader, model, loss_fn)


        filenameModel = PROJECT_ROOT/"models"/str( config_data["config_name"] +"_"+ timestamp+"/"+ config_data["config_name"]+"_epoch_"+str(t+1)+".pth")


        if config_data.get("save_after_every_Epoch", False):
            saveModelCheckpoint(model,filenameModel , t, optimizer, loss_fn)

        config_data["trained_models_performance"][t] = {
            "epoch": t,
            "results": testResult_val,

        }

        if  config_data.get("uses_TestData", False) :
            testResult_test = test_more_metrics(test_dataloader, model, loss_fn, False)

            config_data["trained_models_performance"][t]["results_testDataset"] = testResult_test


        if config_data.get("earlyStopping_active", False):

            result_value = testResult_val[config_data.get("earlyStopping_metric", "Accuracy")]
            if result_value > max_value:
                epochs_without_improvement = max_epochs_without_improvement
                max_value = result_value
                epoch_with_max_value = t

                if not config_data.get("save_after_every_Epoch", False):
                    saveModelCheckpoint(model, filenameModel, t, optimizer, loss_fn)




            else:
                epochs_without_improvement-=1

            if epochs_without_improvement == 0:
                print(f"Early Stoppage nach {max_epochs_without_improvement} Epochen ohne Verbesserung")
                print(f"Bester {config_data.get('earlyStopping_metric', 'Accuracy')} Wert in Epoche: {t}: {max_value}")
                break



    #letzte Modell wird gespeichert
    filenameModel = PROJECT_ROOT / "models" / str(  config_data["config_name"] + "_" + timestamp + "/" + config_data["config_name"] + "_final.pth")
    #saveModelCheckpoint(model, filenameModel, t, optimizer, loss_fn)
    torch.save(model, filenameModel)



    with open(PROJECT_ROOT/"reports+configs"/"reports"/(config_data["config_name"]+"_" +timestamp+"_report.json") , "w") as file:
        json.dump(config_data, file, indent=4)

    print("Done!")


    #now = datetime.now()
    #formatted_filename = now.strftime("models/NeuralNet_%d_%m_%y-%H_%M.pth")



    #saveModelCheckpoint(model,formatted_filename,epochs,optimizer,loss_fn)


if __name__ == "__main__":
    PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
    config_file = "config_mediumNN_model_QIAN.json" # standard config_file wenn keine über die Console spezifiziert wurde
    if len(sys.argv) > 1:
        config_file = sys.argv[1]

    trainNeuralNetwork(PROJECT_ROOT /"reports+configs"/"configs" /config_file)
