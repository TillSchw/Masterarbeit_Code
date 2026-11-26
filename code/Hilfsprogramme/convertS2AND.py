# Code um S2AND von Start zu Ende in Trainingsdaten umzuwandeln
from pathlib import Path
from code.JSON_Code.transformJSON_S2AND_Cluster import transformCluster
from code.JSON_Code.transformJSON_S2AND_Paper import S2AND_Signaturen_grouped_by_paper_IDs, S2AND_Papers_to_new_standard_with_Signatures
from code.JSON_Code.JSON_to_CSV import transformJSONtoCSV
from code.Embeddings.create_embeddings import createEmbeddings
from code.Embeddings.addEmbeddingSimilarity import addSimilarityOfEmbeddings
from code.JSON_Code.createTestAndTrainData import partitionBlocks_2, create_Train_Validation_Test_Files
from code.ML.scaleAttributs import scale_csv_columns, scale_csv_with_saved_scaler
from code.JSON_Code.countUsedPapers import create_trimmed_papers
import sys




PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent





def convertS2AND_full(basis_name, signatures_input_file ,paper_input_file):


    #----------------------------------------------
    #cluster_input_file



    #Methoden um neues JSON Format zu erzeugen

    #Cluster
    print("Block-Datei wird erzeugt...")
    cluster_newFormat_file = PROJECT_ROOT /"data"/"NewJSONFormatData"/(basis_name+"_Clusters.json")
    transformCluster(signatures_input_file,cluster_newFormat_file)

    #
    print("Paper-Datei wird erzeugt...")
    signatures_byID_file = PROJECT_ROOT /"data"/"OriginalData"/(basis_name+"_Signatures_byID.json")
    S2AND_Signaturen_grouped_by_paper_IDs(signatures_input_file, signatures_byID_file)

    paper_newFormat_file = PROJECT_ROOT /"data"/"NewJSONFormatData"/(basis_name+"_Papers.json")
    S2AND_Papers_to_new_standard_with_Signatures(paper_input_file , signatures_byID_file,  paper_newFormat_file)


    #Trimming
    print("Entferne nicht genutzte Paper...")
    paper_newFormat_file_trim = PROJECT_ROOT /"data"/"NewJSONFormatData"/(basis_name+"_Papers_trim.json")

    create_trimmed_papers(paper_newFormat_file,cluster_newFormat_file, paper_newFormat_file_trim)


    #JSON_to_CSV =>Metriken
    print("CSV Datei wird erstellt...")
    fullMetrik_file = PROJECT_ROOT /"data"/"TrainingData"/"TrainingData_2"/(basis_name+"_all.csv")
    transformJSONtoCSV(cluster_newFormat_file, paper_newFormat_file_trim, fullMetrik_file)


    #Embeddings hinzufügen
    print("Embeddings hinzufügen...")
    embedding_file = embedding_path = PROJECT_ROOT / "data" / "Embeddings" / (basis_name+"_Embeddings.pkl")
    fullMetrik_file_with_embeddings = PROJECT_ROOT /"data"/"TrainingData"/"TrainingData_2"/(basis_name+"_all+embeddings.csv")

    createEmbeddings(paper_newFormat_file_trim, embedding_file)

    addSimilarityOfEmbeddings(fullMetrik_file, embedding_file,fullMetrik_file_with_embeddings )




    #Partition
    print("Partitionieren...")
    partition_file = PROJECT_ROOT /"data"/"TrainTestValidationPartitions"/(basis_name+"_Partition.json")
    partitionBlocks_2(cluster_newFormat_file,partition_file,60,20)


    train_file =PROJECT_ROOT /"data"/"TrainingData"/(basis_name+"_TRAIN.csv")
    val_file = PROJECT_ROOT /"data"/"TrainingData"/(basis_name+"_VAL.csv")
    test_file =PROJECT_ROOT /"data"/"TrainingData"/(basis_name+"_TEST.csv")


    create_Train_Validation_Test_Files(fullMetrik_file_with_embeddings,partition_file,train_file,val_file,test_file)


    #Erzeugen von Skalierer + Skalieren
    print("Skalierung wird durchgeführt...")
    scaler_file =   PROJECT_ROOT / "models" /"scaler_models" /(basis_name+"_Scaler.pkl")
    train_file_scaled = PROJECT_ROOT /"data"/"TrainingData"/(basis_name+"_TRAIN_scaled.csv")
    val_file_scaled = PROJECT_ROOT /"data"/"TrainingData"/(basis_name+"_VAL_scaled.csv")
    test_file_scaled =PROJECT_ROOT /"data"/"TrainingData"/(basis_name+"_TEST_scaled.csv")


    columns = ["year_difference","year_1","year_2","titles_char_2_4_ngram","titles_1_3_ngram",
                       "venue_exact_match","venue_similarity_1_3_ngram","venue_similarity_jaroWinkler",
                       "affiliation_exact_match","affiliation_1_3_ngram","affiliation_similarity_jaroWinkler",
                       "cited_papers_jaccard","absolut_together_cited_papers","cite_each_other","citation_data_avaiable",
                       "name_JaroWinkler","name_Jaro","exact_same_forename",
                       "number_shared_coauthors","number_shared_coauthors_2"]



    scale_csv_columns(scaler_file, train_file, columns)

    scale_csv_with_saved_scaler(scaler_file,train_file,train_file_scaled,columns)
    scale_csv_with_saved_scaler(scaler_file,val_file,val_file_scaled,columns)
    scale_csv_with_saved_scaler(scaler_file,test_file,test_file_scaled,columns)

    print("Fertig!")
    print(basis_name + " Dateien sind für ML bereit!")









if __name__ == "__main__":

    #INPUT----------------------------------
    """
    basis_name = "PubMed"#Der Name spezifieziert wie die späteren generierten Dateien gennant werden
    cluster_input_file = PROJECT_ROOT /"data"/"OriginalData"/"pubmed_clusters.json"
    signatures_input_file = PROJECT_ROOT /"data"/"OriginalData"/"pubmed_signatures.json"
    paper_input_file = PROJECT_ROOT /"data"/"OriginalData"/"pubmed_papers.json"

    if len(sys.argv) == 2:
        basis_name = sys.argv[1]
        basis_name_lowercase = basis_name.lower()
        #cluster_input_file = PROJECT_ROOT / "data" / "OriginalData" / (basis_name_lowercase + "_clusters.json")
        signatures_input_file = PROJECT_ROOT / "data" / "OriginalData" / (basis_name_lowercase + "_signatures.json")
        paper_input_file = PROJECT_ROOT / "data" / "OriginalData" / (basis_name_lowercase + "_papers.json")

    elif len(sys.argv) >= 4:
        basis_name = sys.argv[1]
        #cluster_input_file = PROJECT_ROOT / "data" / "OriginalData" / sys.argv[2]
        signatures_input_file = PROJECT_ROOT / "data" / "OriginalData" / sys.argv[2]
        paper_input_file = PROJECT_ROOT / "data" / "OriginalData" / sys.argv[3] """

    basis_name =  "Arnetminer"
    basis_name_lowercase = basis_name.lower()
    # cluster_input_file = PROJECT_ROOT / "data" / "OriginalData" / (basis_name_lowercase + "_clusters.json")
    signatures_input_file = PROJECT_ROOT / "data" / "OriginalData" / (basis_name_lowercase + "_signatures.json")
    paper_input_file = PROJECT_ROOT / "data" / "OriginalData" / (basis_name_lowercase + "_papers.json")



    convertS2AND_full(basis_name, signatures_input_file, paper_input_file)