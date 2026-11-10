import pandas as pd
import joblib
from sklearn.preprocessing import StandardScaler
from pathlib import Path



PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
import sys

def scale_csv_columns(scaler_path, csv_path, columns ): # ="scaler.pkl"


    # CSV-Datei laden
    df = pd.read_csv(csv_path)

    # Prüfen, ob alle angegebenen Spalten vorhanden sind
    missing_columns = [col for col in columns if col not in df.columns]
    if missing_columns:
        raise ValueError( f"Folgende Spalten wurden nicht gefunden: {missing_columns}"  )


    scaler = StandardScaler()
    df[columns] = scaler.fit_transform(df[columns])

    scaler_path = Path(scaler_path)
    scaler_path.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(scaler, scaler_path)

    return df #Veränder Datei erstmal nicht



def scale_csv_with_saved_scaler( scaler_path, input_csv_path, output_csv_path,  columns ):



    scaler = joblib.load(scaler_path)
    df = pd.read_csv(input_csv_path)

    # Prüfen, ob alle angegebenen Spalten vorhanden sind
    missing_columns = [col for col in columns if col not in df.columns]
    if missing_columns:
        raise ValueError( f"Folgende Spalten wurden nicht gefunden: {missing_columns}" )



    df[columns] = scaler.transform(df[columns])
    df.to_csv(output_csv_path, index=False)


#Input für das Programm aus der Command Line:
#Modus: 0 => erstelle Skalierer, 1 => Wende Skalierer an

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent



if len(sys.argv) > 1:
    modus = sys.argv[1]

    scaler_path =  PROJECT_ROOT / "data" / "models" /"scaler_models" / sys.argv[2]
    input_data_path = PROJECT_ROOT / "data" / "TrainingData" / sys.argv[3]

    if modus == "0":
        columns = sys.argv[4:]
        scale_csv_columns(scaler_path,input_data_path,columns)
    elif modus == "1":
        columns = sys.argv[5:]
        output_data_path = PROJECT_ROOT / "data" / "TrainingData" / sys.argv[4]
        scale_csv_with_saved_scaler(scaler_path,input_data_path,output_data_path,columns)








