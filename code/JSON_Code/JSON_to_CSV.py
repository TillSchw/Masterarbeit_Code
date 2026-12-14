import csv
import json
from pathlib import Path


from code.JSON_Code.Metriken import *
from tqdm import tqdm
"""
from Metriken import year_difference, affiliation_similarity_jaroWinkler, venue_similarity_jaroWinkler, \
    getCoAuthorDictList
from Metriken import year_1
from Metriken import year_2
from Metriken import venue_exact_match
from Metriken import venue_similarity_1_3_ngram
from Metriken import affiliation_exact_match
from Metriken import affiliation_1_3_ngram
from Metriken import cited_papers_jaccard
from Metriken import absolut_together_cited_papers
from Metriken import cite_each_other
from Metriken import titles_char_2_4_ngram
from Metriken import titles_1_3_ngram


from Metriken import number_shared_coauthors
from Metriken import number_shared_coauthors_2
from Metriken import name_JaroWinkler
from Metriken import name_Jaro
from Metriken import exact_same_forename

from Metriken import citation_data_avaiable
"""


import sys




#Hier werden die Features festgelegt die erechnet werden sollen #Früher method_list gennant


used_methods = {year_difference: True,
                year_1: True,
                year_2: True,
                titles_char_2_4_ngram: True,
                titles_1_3_ngram: True,

                venue_exact_match: True,
                venue_similarity_1_3_ngram: True,
                venue_similarity_jaroWinkler:True,

                affiliation_exact_match:True,
                affiliation_1_3_ngram: True,
                affiliation_similarity_jaroWinkler:True,

                cited_papers_jaccard:True,
                absolut_together_cited_papers:True,
                cite_each_other: True,
                citation_data_avaiable:True,


                name_JaroWinkler: True,
                name_Jaro:True,
                exact_same_forename:True,

                number_shared_coauthors:True,
                number_shared_coauthors_2: True,
                number_shared_coauthors:True,


}


"""
used_methods={name_JaroWinkler: True,
              name_Jaro:True,
                exact_same_forename:True}




used_methods={number_shared_coauthors_2: True,
              number_shared_coauthors:True}"""

attributeOrder = ["Block","paperID_1","paperID_2","position_1","position_2","cluster_1","cluster_2","equal_cluster", "label"]#Hier wird die Reihenfolge der ersten Attribute festgelegt


#Hier Möglicherweise den Block hinzufügen: Kann für Statistik (wie z.B. Anzahl des Vornamens im Block relevant sein)





def write_block_value_list_to_csv(outputfile,block_value_list):
    with open(outputfile, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, delimiter=",")
        writer.writerows(block_value_list)


def write_csv_header(outputfile, used_methods = used_methods):

    #Die ersten 7 Werte sind fest: Paper1 ID, Paper2 ID, Position 1, Position 2, Clusterkey 1, ClusterKey 2
    #Für Reihenfolge siehe attributeOrder
    #Wenn Headernamen umbennenen=>Über Dict
    #=>Strings in attributeOrder nicht verändern(nur ggf. Reihenfolge anpassen)

    #Danach kommen die Methoden, die in used_methods gespeichert sind

    headerList = attributeOrder.copy()

    for method in used_methods:
        if used_methods[method] == True:
            headerList.append(method.__name__)


    with open(outputfile, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, delimiter=",")
        writer.writerow(headerList)











def transformJSONtoCSV(inputfile_cluster,inputfile_paper, outputfile,used_methods=used_methods):

    with open(inputfile_cluster, 'r', encoding="utf-8") as file1, open(inputfile_paper, 'r', encoding="utf-8") as file2 :
        data_cluster = json.load(file1)
        data_paper = json.load(file2)

    write_csv_header(outputfile,used_methods)

    #Idee: Blockweise die CSV-Datei füllen

    count = 0
    length = len(data_cluster)


    for block in tqdm(data_cluster, desc="Erzeuge Metriken für Blöcke"):



        """count+=1
        if(count%100==0):
            print("Block "+ str(count) +" von "+str(length))"""


        block_value_list = []

        #1. Erstelle ein Dict für den Block, das für jedes Paper den tatsächlichen Autor speichert

        #Dabei wird auch für jedes Paper eine Liste mit den Coauthoren-Permuations erzeugt(damit das pro Paper(im Block nur einmal geschieht))

        co_Autoren_dict = {}

        paper_cluster_dict = {}
        for cluster in data_cluster[block]["Clusters"]:
            for paper in cluster["authorship_Records"]:
                paper_cluster_dict[paper["paper_id"]]=cluster["author_id"]
                co_Autoren_dict[paper["paper_id"]] = getCoAuthorDictList(data_paper,paper["paper_id"] )




        for paper1_index in range(len(data_cluster[block]["OriginalBlock"])):

            for paper2_index in range(paper1_index + 1, len(data_cluster[block]["OriginalBlock"])):



                metaAttributes = {
                "Block":block,
                "paperID_1" :  data_cluster[block]["OriginalBlock"][paper1_index]["paper_id"],
                "paperID_2" : data_cluster[block]["OriginalBlock"][paper2_index]["paper_id"],
                "position_1" : data_cluster[block]["OriginalBlock"][paper1_index]["position"],
                "position_2" : data_cluster[block]["OriginalBlock"][paper2_index]["position"],
                "cluster_1": paper_cluster_dict[data_cluster[block]["OriginalBlock"][paper1_index]["paper_id"]],
                "cluster_2": paper_cluster_dict[data_cluster[block]["OriginalBlock"][paper2_index]["paper_id"]],
                "co_author_dict"    :co_Autoren_dict,
                }
                metaAttributes["equal_cluster"]= metaAttributes["cluster_1"]==metaAttributes["cluster_2"]
                metaAttributes["label"] = 1 if metaAttributes["equal_cluster"] else 0




                value_list = []
                for attribut in attributeOrder:
                    value_list.append(metaAttributes[attribut])

                for method in used_methods:
                    if used_methods[method]==True:
                        value_list.append(method(data_paper,metaAttributes))




                block_value_list.append(value_list)



        write_block_value_list_to_csv(outputfile,block_value_list)






#transformJSONtoCSV("data/dblp_cluster.json","data/dblp_paper.json","data/outputFile2.csv")

#transformJSONtoCSV("data/output_Cluster_1401.json","data/kisti_paper_transformed.json", "data/output_kisti.csv")

if __name__ == "__main__":
    PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

    cluster_file = "kisti_cluster_SMALL.json"   #"dblp_cluster_full_final.json"
    if len(sys.argv) > 1:
        cluster_file = sys.argv[1]
    input_path_cluster = PROJECT_ROOT / "data" / "NewJSONFormatData" / cluster_file


    paper_file =   "kisti_Papers.json"   #"dblp_paper_full_final.json"
    if len(sys.argv) > 2:
        paper_file = sys.argv[2]
    input_path_paper = PROJECT_ROOT /"data"/"NewJSONFormatData"/paper_file #Nur auf Helmholz Server(für meinen Laptop zu groß)



    output_file = "kistiTEST.csv"
    if len(sys.argv) > 3:
        output_file = sys.argv[3]
    output_path = PROJECT_ROOT /"data"/"TrainingData"/output_file



    transformJSONtoCSV(input_path_cluster,input_path_paper,output_path )








#transformJSONtoCSV("data/kisti_cluster_SMALL.json","data/kisti_paper_SMALL.json","data/kisti_CSV_SMALL_1807.csv")
#transformJSONtoCSV("data/kisti_Cluster_FULL.json","data/kisti_Papers_Full.json","data/kisti_CSV_BIG_2804.csv")
#transformJSONtoCSV("data/dblp_cluster_full.json","data/dblp_paper_full.json","data/DBLP_Learning_FULL.csv")
