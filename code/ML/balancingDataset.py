import pandas as pd

from pathlib import Path
import sys



PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
dataPath = PROJECT_ROOT /"data"/"TrainingData"

#Code mit ChatGPT erzeugt

def print_label_distribution(csvFile):

    #df = pd.read_csv(dataPath/csvFile)

    df = pd.read_csv(csvFile, sep=None, engine="python")

    if "label" not in df.columns:
        raise ValueError("Die CSV enthält keine Spalte 'label'.")

    counts = df["label"].value_counts().sort_index()

    negatives = counts.get(0, 0)
    positives = counts.get(1, 0)
    total = negatives + positives

    print(f"Gesamtanzahl: {total}")
    print(f"Negative (0): {negatives} ({negatives/total:.2%})")
    print(f"Positive (1): {positives} ({positives/total:.2%})")

    if negatives > 0:
        print(f"Positiv : Negativ = {positives/negatives:.2f} : 1")
    else:
        print("Keine negativen Beispiele vorhanden.")



#print_label_distribution("kisti_full_TRAIN.csv")


def balance_positive_samples(
    csv_file: str,
    output_file: str,
    target_ratio: float = 1,
    random_state: int = 42
):
    """
    Entfernt zufällig positive Beispiele (Label=1), sodass das gewünschte
    Verhältnis Positive:Negative entsteht.

    Beispiel:
        target_ratio = 1.0  -> 1:1
        target_ratio = 2.0  -> 2:1
        target_ratio = 0.5  -> 1:2
    """


    if target_ratio <= 0:
        raise ValueError("target_ratio muss größer als 0 sein.")

    df = pd.read_csv(csv_file)

    if "label" not in df.columns:
        raise ValueError("Die CSV enthält keine Spalte 'label'.")

    positives = df[df["label"] == 1]
    negatives = df[df["label"] == 0]

    num_neg = len(negatives)
    num_pos = len(positives)

    desired_pos = int(round(num_neg * target_ratio))

    if desired_pos >= num_pos:
        print("Es müssen keine positiven Beispiele entfernt werden.")
        df.to_csv(output_file, index=False)
        return

    positives_sampled = positives.sample(
        n=desired_pos,
        random_state=random_state
    )

    balanced_df = pd.concat([negatives, positives_sampled])

    # Reihenfolge zufällig mischen
    balanced_df = balanced_df.sample(
        frac=1,
        random_state=random_state
    ).reset_index(drop=True)

    balanced_df.to_csv(output_file, index=False)

    print("Neue Verteilung:")
    print(f"Negative: {len(negatives)}")
    print(f"Positive: {len(positives_sampled)}")
    print(f"Verhältnis Positiv:Negativ = {len(positives_sampled)/len(negatives):.2f}:1")



if __name__ == "__main__":
    if len(sys.argv) >= 2:
        inputMode = int(sys.argv[1])

        if inputMode == 2:

            inputfile = dataPath/sys.argv[2]
            outputfile = dataPath/sys.argv[3]
            if len(sys.argv) == 4:
                balance_positive_samples(inputfile,outputfile)
            if len(sys.argv) == 5:
                balance_positive_samples(inputfile,outputfile,float(sys.argv[4]))
            if len(sys.argv) == 6:
                balance_positive_samples(inputfile,outputfile,float(sys.argv[4]),int(sys.argv[5]))


        else:
            print_label_distribution(dataPath/sys.argv[2])



    else:
        print("Keine Argument Übergeben")