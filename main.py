import torch
from torch import nn



from MyNeuralNetwork import Model
from MyNeuralNetwork import train
from MyNeuralNetwork import test
from MyNeuralNetwork import saveModelCheckpoint

from CSVDataSet import CSVDataset

from datetime import datetime

from torch.utils.data import DataLoader

#Hier werden die verschiedenen Bestandteile zusammengeführt um das Modell zu trainieren





#train_dataset = CSVDataset("data/kisti_small_TRAIN.csv")
#test_dataset = CSVDataset("data/kisti_small_TEST.csv")# Hier werden die Validationsdaten verwenden

#train_dataset  = CSVDataset("data/kisti_small_TEST_2.csv")
#test_dataset = CSVDataset("data/kisti_small_TEST_2.csv") #Durch unterschiedliche Block größe ist das so sinvoller...


train_dataset  = CSVDataset("data/kisti_full_TRAIN.csv")
test_dataset = CSVDataset("data/kisti_full_VALIDATION.csv")

train_dataloader = DataLoader(train_dataset, batch_size=32, shuffle=True)
test_dataloader = DataLoader(test_dataset, batch_size=32)


for X, y, idx in test_dataloader:
    print(f"Shape of X [N, C, H, W]: {X.shape}")
    print(f"Shape of y: {y.shape} {y.dtype}")
    break

device = torch.accelerator.current_accelerator().type if torch.accelerator.is_available() else "cpu"
print(f"Using {device} device")



model = Model(input_dim=X.shape[1]).to(device)
print(model)



loss_fn = nn.BCEWithLogitsLoss() #Binäre Klassifikation/ Ist True oder False
optimizer = torch.optim.Adam(model.parameters(),lr=3e-3)   #lr=1e-3)


epochs = 5
for t in range(epochs):
    print(f"Epoch {t+1}\n-------------------------------")
    train(train_dataloader, model, loss_fn, optimizer)
    test(test_dataloader, model, loss_fn)
print("Done!")


now = datetime.now()
formatted_filename = now.strftime("models/NeuralNet_%d_%m_%y-%H_%M.pth")



saveModelCheckpoint(model,formatted_filename,epochs,optimizer,loss_fn)
