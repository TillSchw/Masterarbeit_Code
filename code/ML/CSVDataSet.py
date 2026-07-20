import torch
import pandas as pd
import numpy as np
from torch.utils.data import DataLoader, Dataset
import torch.utils

from sklearn.preprocessing import StandardScaler




class CSVDataset(Dataset):
    label = "label"
    values_to_drop = ["Block","paperID_1", "paperID_2", "cluster_1", "cluster_2","equal_cluster","label"] #label



    def __init__(self, csv_file):
        csv_data = pd.read_csv(csv_file)

        self.metadata = csv_data[self.values_to_drop].copy()
        self.metadata["position_1"] = csv_data["position_1"]
        self.metadata["position_2"] = csv_data["position_2"]


        y_temp = csv_data[self.label].astype("float32")

        df = csv_data.drop(self.values_to_drop, axis=1)
        df = df.replace({True: 1, False: 0})
        X_temp = df.values

        X_temp = StandardScaler().fit_transform(X_temp)
        self.X = torch.tensor(X_temp, dtype=torch.float32)
        self.y = torch.tensor(y_temp, dtype=torch.float32)


    def getNumberFeatures(self):
        return self.X.shape[1]

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):

        return self.X[idx],self.y[idx], idx




