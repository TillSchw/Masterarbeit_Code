import sys
import csv
from pathlib import Path


#Code mit ChatGPT erzeugt

def combine_csv(output_file, input_files):
    with open(output_file, 'w', newline='', encoding='utf-8') as outfile:
        writer = None

        for i, input_file in enumerate(input_files):
            with open(input_file, 'r', newline='', encoding='utf-8') as infile:
                reader = csv.reader(infile)

                header = next(reader)

                if writer is None:
                    writer = csv.writer(outfile)
                    writer.writerow(header)

                for row in reader:
                    writer.writerow(row)


if __name__ == "__main__":

    PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
    data_path = PROJECT_ROOT /"data"/"TrainingData"

    if len(sys.argv) > 2:
        #combine_csv(sys.argv[1], sys.argv[2:])
        input_files = [data_path / arg for arg in sys.argv[2:]]
        output_file = data_path / sys.argv[1]

        combine_csv(output_file, input_files)