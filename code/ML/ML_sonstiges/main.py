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

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent





#Einlesen der Config Informationen
#Config File enthält Folgende Attribute
#Name der Configuration
#Gibt Struktur Neuronales Netzwerk an: True/False
#Struktur Neuronales Netzwerk
#Pfad für Trainingsdaten
#Pfad für Validationsdaten
#Pfad für Testdata
#Anzahl Epochen




#Abgeleitete Daten
#Namen/Ordner für Modelle (jeweils+Timestamp)


now = datetime.now()
timestamp = now.strftime("%d_%m_%y-%H_%M")
print("timestamp: " , timestamp)


config_file = "config3.json" # standard config_file wenn keine über die Console spezifiziert wurde
if len(sys.argv) > 1:
    config_file = sys.argv[1]



with open(PROJECT_ROOT /"reports+configs"/"configs" /config_file, "r") as file:
    config_data = json.load(file)


Path(PROJECT_ROOT/"models"/str( config_data["config_name"] +"_"+ timestamp)).mkdir(parents=True, exist_ok=True)



train_dataset  = CSVDataset(PROJECT_ROOT / config_data["path_trainData"])#"data/kisti_full_TRAIN.csv")
val_dataset = CSVDataset(PROJECT_ROOT / config_data["path_validationData"])
test_dataset = CSVDataset(PROJECT_ROOT / config_data["path_testData"])#"data/kisti_full_VALIDATION.csv")


train_dataloader = DataLoader(train_dataset, batch_size=32, shuffle=True)
val_dataloader = DataLoader(val_dataset, batch_size=32)
test_dataloader = DataLoader(test_dataset, batch_size=32)


for X, y, idx in val_dataloader:
    print(f"Shape of X [N, C, H, W]: {X.shape}")
    print(f"Shape of y: {y.shape} {y.dtype}")
    break

device = torch.accelerator.current_accelerator().type if torch.accelerator.is_available() else "cpu"
print(f"Using {device} device")


if config_data["specifies_structure"] == False:
    print("Using Standard Neuronal Net Configuration")
    model = Model(input_dim=X.shape[1]).to(device)

else:
    print("Using specified Architecture from Configuration")
    model = Model(input_dim=X.shape[1],description=config_data["structure_description"]).to(device)

print(model)



loss_fn = nn.BCEWithLogitsLoss() #Binäre Klassifikation/ Ist True oder False
#optimizer = torch.optim.Adam(model.parameters(),lr=3e-3)   #lr=1e-3)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)  #weight_decay=1e-4 )

epochs = config_data["number_epochs"]

config_data["trained_models_performance"] =  {}

for t in range(epochs):
    print(f"Epoch {t+1}\n-------------------------------")
    train(train_dataloader, model, loss_fn, optimizer)
    #testResult = test(test_dataloader, model, loss_fn)
    testResult_val = test_more_metrics(val_dataloader, model, loss_fn)
    testResult_test = test_more_metrics(test_dataloader, model, loss_fn, False)

    filenameModel = PROJECT_ROOT/"models"/str( config_data["config_name"] +"_"+ timestamp+"/"+ config_data["config_name"]+"_epoch_"+str(t+1)+".pth")
    saveModelCheckpoint(model,filenameModel , t, optimizer, loss_fn)

    config_data["trained_models_performance"][t] = {
        "epoch":t,
        "results":testResult_val,
        "results_testDataset": testResult_test,
    }



with open(PROJECT_ROOT/"reports+configs"/"reports"/(config_data["config_name"]+"_" +timestamp+"_report.json") , "w") as file:
    json.dump(config_data, file, indent=4)

print("Done!")


#now = datetime.now()
#formatted_filename = now.strftime("models/NeuralNet_%d_%m_%y-%H_%M.pth")



#saveModelCheckpoint(model,formatted_filename,epochs,optimizer,loss_fn)
