import json




def createSmallSubSet_Blocks(inputfile,outputfile, anzahlBlöcke):


    with open(inputfile, 'r') as file:
        data = json.load(file)

    new_json = {}
    count = 0
    for key in data:
        new_json[key]=data[key]
        count+=1
        if count>=anzahlBlöcke:
            break

    with open(outputfile, "w") as f:
        json.dump(new_json, f, indent=4)

#createSmallSubSet_Blocks("data/output_Cluster_1401.json", "data/kisti_cluster_SMALL.json",10)

createSmallSubSet_Blocks("data/publication_metadata_full.json","data/dblp_full_subset.json",10000)


def createSmallSubSet_Paper(inputfile_cluster,inputfile_paper, outputfile):

    with open(inputfile_cluster, 'r') as file1, open(inputfile_paper, 'r') as file2 :
        data_cluster = json.load(file1)
        data_paper = json.load(file2)

    new_json = {}
    for key in data_cluster:
        for signatur in data_cluster[key]["OriginalBlock"]:
            paper_id = signatur["paper_id"]
            new_json[paper_id]=data_paper[paper_id]

    with open(outputfile, "w") as f:
        json.dump(new_json, f, indent=4)


#createSmallSubSet_Paper("data/kisti_cluster_SMALL.json","data/kisti_paper_transformed.json","data/kisti_paper_SMALL.json")





