import json
import pandas as pd
import random

import sys
from pathlib import Path




def readBlocks(inputfile):
    with open(inputfile, 'r') as file:
        data = json.load(file)

    keys = list(data.keys())
    #print(keys)
    return keys



def partitionBlocks(inputfile, outputfile):

    keys = readBlocks(inputfile)

    random.seed(42)
    random.shuffle(keys)


    train_test_split_ratio = 0.8
    split_idx = int(len(keys) * train_test_split_ratio)

    # Partition
    train_keys = keys[:split_idx]
    test_keys = keys[split_idx:]


    dict = {"train_blocks":train_keys,
            "test_blocks":test_keys,
            }

    with open(outputfile, "w", encoding="utf-8") as f:
        json.dump(dict, f, indent=4)


def partitionBlocks_2(inputfile, outputfile, percent_Train=70, percent_Test=15,seed=42):
    #Inputfile = Cluster
    #Outputfile = JSON-Datei mit einer Liste welcher Block in welchem Datensatz



    if percent_Train+ percent_Test>100:
        print("Mehr als 100%")




    keys = readBlocks(inputfile)
    random.seed(seed)
    #random.seed(42)
    random.shuffle(keys)



    split_idx_1 = int(len(keys) * (percent_Train/100))
    split_idx_2 = int(len(keys) * ((percent_Train+percent_Test)/100))

    print(split_idx_1)
    print(split_idx_2)

    # Partition
    train_keys = keys[:split_idx_1]
    test_keys = keys[split_idx_1:split_idx_2]
    validation_keys = keys[split_idx_2:]


    dict = {"train_blocks":train_keys,
            "test_blocks":test_keys,
            "validation_blocks":validation_keys
            }

    with open(outputfile, "w", encoding="utf-8") as f:
        json.dump(dict, f, indent=4)



def createTrainAndTestFiles(csv_inputfile, partition_inputfile, csv_TRAIN_outputfile, csv_TEST_outputfile):
    df = pd.read_csv(csv_inputfile, sep=";")

    with open(partition_inputfile, 'r') as file:
        data = json.load(file)
    train_blocks = data["train_blocks"]
    test_blocks = data["test_blocks"]

    print(list(df.columns))
    print(df.shape)

    block_column = "Block"
    # Split the data
    train_df = df[df[block_column].isin(train_blocks)]
    test_df = df[df[block_column].isin(test_blocks)]

    # Save to new CSV files
    train_df.to_csv(csv_TRAIN_outputfile, index=False)
    test_df.to_csv(csv_TEST_outputfile, index=False)


def create_Train_Validation_Test_Files(csv_inputfile, partition_inputfile, csv_TRAIN_outputfile,csv_VALIDATION_outputfile, csv_TEST_outputfile):
    df = pd.read_csv(csv_inputfile, sep=",")

    with open(partition_inputfile, 'r') as file:
        data = json.load(file)
    train_blocks = data["train_blocks"]
    validation_blocks = data["validation_blocks"]
    test_blocks = data["test_blocks"]

    print(list(df.columns))
    print(df.shape)

    block_column = "Block"
    # Split the data
    train_df = df[df[block_column].isin(train_blocks)]
    validation_df= df[df[block_column].isin(validation_blocks)]
    test_df = df[df[block_column].isin(test_blocks)]

    # Save to new CSV files
    train_df.to_csv(csv_TRAIN_outputfile, index=False)
    validation_df.to_csv(csv_VALIDATION_outputfile, index=False)
    test_df.to_csv(csv_TEST_outputfile, index=False)

#readBlocks("data/kisti_cluster_SMALL.json")


#partitionBlocks("data/kisti_cluster_SMALL.json", "data/kisti_small_test_train_blocks.json")


#createTrainAndTestFiles("data/kisti_CSV_SMALL_2304_1.csv","data/kisti_small_test_train_blocks.json",
 #                       "data/kisti_small_TRAIN_1.csv","data/kisti_small_TEST_1.csv")


#partitionBlocks_2("data/kisti_cluster_SMALL.json", "data/kisti_small_blocks.json")

#create_Train_Validation_Test_Files("data/kisti_CSV_SMALL_2804.csv","data/kisti_small_blocks.json",
 #              "data/kisti_small_TRAIN_2.csv","data/kisti_small_VALIDATION_2.csv","data/kisti_small_TEST_2.csv")


"""
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
partition_name = "kistiFUllPartition_60_20_20_42.json"
partition_path = PROJECT_ROOT /"data"/"TrainTestValidationPartitions"/partition_name


cluster_file_Name = "kisti_Cluster_FULL.json"
cluster_file_path = PROJECT_ROOT /"data"/"NewJSONFormatData"/cluster_file_Name

partitionBlocks_2(cluster_file_path,partition_path,60,20)



csvFile = "kistiFULL.csv"
csvPath = PROJECT_ROOT /"data"/"TrainingData"/csvFile

training_file = "kistiFULL_train.csv"
trainPath = PROJECT_ROOT /"data"/"TrainingData"/training_file

validation_file =  "kistiFULL_val.csv"
validationPath = PROJECT_ROOT /"data"/"TrainingData"/validation_file



test_file = "kistiFULL_test.csv"
testPath = PROJECT_ROOT /"data"/"TrainingData"/test_file




create_Train_Validation_Test_Files (csvPath, partition_path, trainPath,validationPath,testPath)"""

"""
create_Train_Validation_Test_Files("data/kisti_CSV_BIG_2804.csv","data/kisti_full_blocks.json",
           "data/kisti_full_TRAIN.csv","data/kisti_full_VALIDATION.csv",
                                   "data/kisti_full_TEST.csv")"""

if __name__ == "__main__":
    PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
    partition_name = "DBLPfullPartition.json"
    partition_path = PROJECT_ROOT /"data"/"TrainTestValidationPartitions"/partition_name


    cluster_file_Name = "dblp_cluster_full_final.json"
    cluster_file_path = PROJECT_ROOT /"data"/"NewJSONFormatData"/cluster_file_Name

    partitionBlocks_2(cluster_file_path,partition_path,60,20)