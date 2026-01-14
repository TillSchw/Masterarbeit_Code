import csv
import json


def year_difference(data_paper,meta_data):


    year1 = data_paper[meta_data["paperID_1"]]["year"]
    year2 = data_paper[meta_data["paperID_2"]]["year"]

    return  abs(year1 - year2) #DBLP Daten passen nicht zusammen =>Testen mit S2AND Papern




def write_block_value_list_to_csv(outputfile,block_value_list):
    with open(outputfile, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, delimiter=";")
        writer.writerows(block_value_list)





#Hier werden die Features festgelegt die erechnet werden sollen #Früher method_list gennant
used_methods = {year_difference: True}




attributeOrder = ["paperID_1","paperID_2","position_1","position_2","cluster_1","cluster_2","equal_cluster"]#Hier wird die Reihenfolge der ersten Attribute festgelegt

def write_csv_header(outputfile):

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
        writer = csv.writer(f, delimiter=";")
        writer.writerow(headerList)











def transformJSONtoCSV(inputfile_cluster,inputfile_paper, outputfile):

    with open(inputfile_cluster, 'r') as file1, open(inputfile_paper, 'r') as file2 :
        data_cluster = json.load(file1)
        data_paper = json.load(file2)

    write_csv_header(outputfile)

    #Idee: Blockweise die CSV-Datei füllen


    for block in data_cluster:

        block_value_list = []

        #1. Erstelle ein Dict für den Block, das für jedes Paper den tatsächlichen Autor speichert

        paper_cluster_dict = {}
        for cluster in data_cluster[block]["Clusters"]:
            for paper in cluster["authorship_Records"]:
                paper_cluster_dict[paper["paper_id"]]=cluster["author_id"]


        for paper1_index in range(len(data_cluster[block]["OriginalBlock"])):

            for paper2_index in range(paper1_index + 1, len(data_cluster[block]["OriginalBlock"])):



                metaAttributes = {
                "paperID_1" :  data_cluster[block]["OriginalBlock"][paper1_index]["paper_id"],
                "paperID_2" : data_cluster[block]["OriginalBlock"][paper2_index]["paper_id"],
                "position_1" : data_cluster[block]["OriginalBlock"][paper1_index]["position"],
                "position_2" : data_cluster[block]["OriginalBlock"][paper2_index]["position"],
                "cluster_1": paper_cluster_dict[data_cluster[block]["OriginalBlock"][paper1_index]["paper_id"]],
                "cluster_2": paper_cluster_dict[data_cluster[block]["OriginalBlock"][paper2_index]["paper_id"]],
                }
                metaAttributes["equal_cluster"]= metaAttributes["cluster_1"]==metaAttributes["cluster_2"]




                value_list = []
                for attribut in attributeOrder:
                    value_list.append(metaAttributes[attribut])

                for method in used_methods:
                    if used_methods[method]==True:
                        value_list.append(method(data_paper,metaAttributes))




                block_value_list.append(value_list)



        write_block_value_list_to_csv(outputfile,block_value_list)






#transformJSONtoCSV("data/dblp_cluster.json","data/dblp_paper.json","data/outputFile2.csv")

transformJSONtoCSV("data/output_Cluster_1401.json","data/kisti_paper_transformed.json", "data/output_kisti.csv")





