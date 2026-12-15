#Hier wird das Neuronale Netz und die notwendigen Hilfsfunktionen definiert

import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score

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


"""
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
def getLayer(layer, input_dim = None): #Generell keine überladungen in Python
    #Nur die Layer umgesetzt, die ich in der Masterarbeit benötigt habe
    if not input_dim is None:
        if layer["layerType"]=="Linear":
            return nn.Linear(input_dim, layer["outputDim"])

    else:
        if layer["layerType"]=="Linear":
            return nn.Linear( layer["inputDim"], layer["outputDim"])

        if layer["layerType"] == "ReLU":
            return nn.ReLU()

        print("ERROR: layerType not Found")




def train(dataloader, model, loss_fn, optimizer):
    device = torch.accelerator.current_accelerator().type if torch.accelerator.is_available() else "cpu"

    size = len(dataloader.dataset)
    model.train()

    # Zähler für Klassen
    correct_class_0 = 0
    correct_class_1 = 0
    total_class_0 = 0
    total_class_1 = 0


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

        # Accuracy berechnen
        predicted = (pred >= 0).float()

        correct_class_0 += ((predicted == 0) & (y == 0)).sum().item()
        correct_class_1 += ((predicted == 1) & (y == 1)).sum().item()

        total_class_0 += (y == 0).sum().item()
        total_class_1 += (y == 1).sum().item()


        if batch % 100 == 0:
            loss, current = loss.item(), (batch + 1) * len(X)
            print(f"loss: {loss:>7f}  [{current:>5d}/{size:>5d}]")

    # Accuracy für beide Klassen
    acc_class_0 = 100 * correct_class_0 / total_class_0 if total_class_0 > 0 else 0
    acc_class_1 = 100 * correct_class_1 / total_class_1 if total_class_1 > 0 else 0
    avg_acc = (acc_class_0 + acc_class_1) / 2


    print(f"Average Accuracy (Balanced): {avg_acc:.2f}%")
    print(f"Accuracy Klasse 0: {acc_class_0:.2f}% ({correct_class_0}/{total_class_0})")
    print(f"Accuracy Klasse 1: {acc_class_1:.2f}% ({correct_class_1}/{total_class_1})")
    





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

def test_more_metrics(dataloader, model, loss_fn, isVal_Dataset = True):
    device = (
        torch.accelerator.current_accelerator().type
        if torch.accelerator.is_available()
        else "cpu"
    )

    model.eval()

    test_loss = 0.0

    #Zusätzliche Metriken sind von ChatGPT generiert
    # Confusion Matrix Counter
    TP, TN, FP, FN = 0, 0, 0, 0

    # AUROC: Collect predictions and ground truth
    all_probs = []
    all_targets = []



    with torch.no_grad():
        for X, y, idx in dataloader:
            X = X.to(device)
            y = y.to(device).float()

            logits = model(X).squeeze(-1)

            test_loss += loss_fn(logits, y).item()

            probs = torch.sigmoid(logits)
            preds = (probs > 0.5).float()

            # Collect data for AUROC
            all_probs.extend(probs.cpu().numpy())
            all_targets.extend(y.cpu().numpy())

            # Confusion Matrix
            TP += ((preds == 1) & (y == 1)).sum().item()
            TN += ((preds == 0) & (y == 0)).sum().item()
            FP += ((preds == 1) & (y == 0)).sum().item()
            FN += ((preds == 0) & (y == 1)).sum().item()

    # Average Loss
    test_loss /= len(dataloader)

    # Accuracy
    total = TP + TN + FP + FN
    accuracy = (TP + TN) / total if total > 0 else 0.0

    # Class-specific metrics
    accuracy_class_0 = TN / (TN + FP) if (TN + FP) > 0 else 0.0
    accuracy_class_1 = TP / (TP + FN) if (TP + FN) > 0 else 0.0

    # Precision
    precision_0 = TN / (TN + FN) if (TN + FN) > 0 else 0.0
    precision_1 = TP / (TP + FP) if (TP + FP) > 0 else 0.0

    # Recall
    recall_0 = accuracy_class_0
    recall_1 = accuracy_class_1

    # F1 Score
    f1_0 = (
        2 * precision_0 * recall_0 / (precision_0 + recall_0)
        if (precision_0 + recall_0) > 0 else 0.0
    )

    f1_1 = (
        2 * precision_1 * recall_1 / (precision_1 + recall_1)
        if (precision_1 + recall_1) > 0 else 0.0
    )

    # Balanced Accuracy
    balanced_accuracy = (recall_0 + recall_1) / 2

    # AUROC
    if len(set(all_targets)) == 2:
        auroc = roc_auc_score(all_targets, all_probs)
    else:
        auroc = float("nan")

    if isVal_Dataset == True: #Beim Training werden nur Resultate vom Validation Set angezeigt
        # #Daten werden auch vom Test-Set erhoben um im Nachgang die Effektivität von early Stoppage einfacher/direkt bestimmen zu können
        print(
            f"Test Error:\n"
            f" Accuracy: {100 * accuracy:.2f}%\n"
            f" Accuracy Class 0: {100 * accuracy_class_0:.2f}%\n"
            f" Accuracy Class 1: {100 * accuracy_class_1:.2f}%\n"
            f" Balanced Accuracy: {100 * balanced_accuracy:.2f}%\n"
            f" AUROC: {auroc:.4f}\n"
            f" Avg Loss: {test_loss:.6f}\n"
        )

    return {
        "Accuracy": 100 * accuracy,
        "Accuracy_Class_0": 100 * accuracy_class_0,
        "Accuracy_Class_1": 100 * accuracy_class_1,
        "Precision_Class_0": precision_0,
        "Precision_Class_1": precision_1,
        "Recall_Class_0": recall_0,
        "Recall_Class_1": recall_1,
        "F1_Class_0": f1_0,
        "F1_Class_1": f1_1,
        "Balanced_Accuracy": 100 * balanced_accuracy,
        "AUROC": auroc,
        "Avg_loss": test_loss,
        "TP": TP,
        "TN": TN,
        "FP": FP,
        "FN": FN
    }



def saveModelCheckpoint(model, filename, epoch, optimizer,loss_fn):
    torch.save({
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "loss": loss_fn,
    }, filename) #FileName Ending with ptn