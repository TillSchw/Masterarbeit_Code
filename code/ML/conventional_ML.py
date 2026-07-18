#Konventionelles ML um Datenqualität, etc. zu überprüfen
import pickle

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from pathlib import Path
from datetime import datetime
import json

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
train_path = PROJECT_ROOT /"data"/ "TrainingData"/"kisti_full_TRAIN.csv"


name = "RandomForrest_1"
now = datetime.now()
timestamp = now.strftime("%d_%m_%y-%H_%M")

#Training
df = pd.read_csv(train_path)

X_train = df.drop(["Block","paperID_1", "paperID_2", "cluster_1", "cluster_2","equal_cluster","label"], axis=1)
y_train = df["label"]                # target label



#Test
#Training

validation_path = PROJECT_ROOT /"data"/ "TrainingData"/"kisti_full_VALIDATION.csv"
df = pd.read_csv(validation_path)

X_test = df.drop(["Block","paperID_1", "paperID_2", "cluster_1", "cluster_2","equal_cluster","label"], axis=1)
y_test = df["label"]                # target label






print("Train size:", X_train.shape)
print("Test size:", X_test.shape)

# 4. Create Random Forest model
model = RandomForestClassifier(
    n_estimators=100,   # number of trees
    random_state=42
)

# 5. Train model
model.fit(X_train, y_train)

# 6. Predict on test data
y_pred = model.predict(X_test)

# 7. Evaluate
accuracy = accuracy_score(y_test, y_pred)
print("Accuracy:", accuracy)

print("\nDetailed report:")
print(classification_report(y_test, y_pred))

report = classification_report(y_test, y_pred, output_dict=True)
report_name = name+"_"+timestamp+"_report.json"
with open(PROJECT_ROOT/"reports+configs"/"reports"/report_name, "w") as f:
    json.dump(report, f, indent=4)

#Modell abspeichern



name_model = name +"_"+ timestamp +".pkl"

with open(PROJECT_ROOT/"models"/name_model, "wb") as f:
    pickle.dump(model, f)