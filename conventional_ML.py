#Konventionelles ML um Datenqualität, etc. zu überprüfen

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

#Training
df = pd.read_csv("data/kisti_full_TRAIN.csv")

X_train = df.drop(["Block","paperID_1", "paperID_2", "cluster_1", "cluster_2","equal_cluster","label"], axis=1)
y_train = df["label"]                # target label



#Test
#Training
df = pd.read_csv("data/kisti_full_VALIDATION.csv")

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