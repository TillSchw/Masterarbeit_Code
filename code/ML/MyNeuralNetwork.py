#Hier wird das Neuronale Netz und die notwendigen Hilfsfunktionen definiert

import torch
import torch.nn as nn

class Model(nn.Module):
    def __init__(self, input_dim, description = None):
        super().__init__()

        if description is None:
            self.net = nn.Sequential(
                nn.Linear(input_dim, 128),
                nn.ReLU(),
                nn.Linear(128, 64),
                nn.ReLU(),
                nn.Linear(64, 32),
                nn.ReLU(),
                nn.Linear(32, 1)
            )
        else: # Der * "entpackt" die Liste der übergebenen Komponenten
            self.net = nn.Sequential(*getNeuralNetComponents(description,input_dim))







    def forward(self, x):
        return self.net(x)



def getNeuralNetComponents(description, input_dim):
    #Idee bekommt die Konfiguration in Form einer JSON File übergeben und baut daraus das Neuronale Netz
    #=>Konfiguration muss nur in JSON Files angepasst werden

    layers = []
    layers.append(getLayer(description[0],input_dim))

    for layer in description[1:]:
        layers.append(getLayer(layer))
    return layers



def getLayer(layer):  
    if layer["layerType"] == "Linear":
        return nn.Linear(layer["inputDim"], layer["outputDim"])

    if layer["layerType"] == "ReLU":
        return nn.ReLU()

    print("ERROR: layerType not Found")

def getLayer(layer, input_dim):
    if layer["layerType"] == "Linear":
        return nn.Linear(input_dim, layer["outputDim"])

"""
def getLayer(layer, input_dim = None): #Bei normalen funktionen kann einfach überladen werden

    if not input_dim is None:
        if layer["layerType"]=="Linear":
            return nn.Linear(input_dim, layer["outputDim"])

    else:
        if layer["layerType"]=="Linear":
            return nn.Linear( layer["inputDim"], layer["outputDim"])

        if layer["layerType"] == "ReLU":
            return nn.ReLU()

        print("ERROR: layerType not Found")"""




def train(dataloader, model, loss_fn, optimizer):
    device = torch.accelerator.current_accelerator().type if torch.accelerator.is_available() else "cpu"

    size = len(dataloader.dataset)
    model.train()
    for batch, (X, y, idx) in enumerate(dataloader):
        X, y = X.to(device), y.to(device).float()

        # Compute prediction error
        pred = model(X).squeeze(-1)

        #print(pred.shape) # torch.Size([32])
        #print(y.shape) #torch.Size([32])

        loss = loss_fn(pred, y)

        # Backpropagation
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()

        if batch % 100 == 0:
            loss, current = loss.item(), (batch + 1) * len(X)
            print(f"loss: {loss:>7f}  [{current:>5d}/{size:>5d}]")


def test(dataloader, model, loss_fn):
    device = torch.accelerator.current_accelerator().type if torch.accelerator.is_available() else "cpu"


    size = len(dataloader.dataset)
    num_batches = len(dataloader)
    model.eval()
    test_loss, correct = 0, 0
    with torch.no_grad():
        for X, y, idx in dataloader:
            X, y = X.to(device), y.to(device).float()




            logits = model(X).squeeze(-1)


            test_loss += loss_fn(logits, y).item()

            probs = torch.sigmoid(logits)
            preds = (probs > 0.5).float()




            correct += (preds == y).sum().item()


    test_loss /= num_batches
    correct /= size
    print(f"Test Error: \n Accuracy: {(100*correct):>0.1f}%, Avg loss: {test_loss:>8f} \n")

    return {"Accuracy":  (100*correct) , "Avg_loss": test_loss}


def saveModelCheckpoint(model, filename, epoch, optimizer,loss_fn):
    torch.save({
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "loss": loss_fn,
    }, filename) #FileName Ending with ptn