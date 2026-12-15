import json
from pathlib import Path



def transformJSON_DBLP_Cluster(inputfile,outputfile):
    with open(inputfile, 'r') as file:
        data = json.load(file)
        counter = 0
        new_json = {}


        for block in data:
            newBlock = {"Block_ID":block["source"]["author_dblp_key"]}

            newRecords = []
            for record in block["source"]["authorship_records"]:
                newRecord = {"paper_id":record["publication_dblp_key"],
                             "position":record["author_position"] }
                newRecords.append(newRecord)
            newBlock["OriginalBlock"] = newRecords
            newBlock["Clusters"] = []

            for cluster in block["target"]:
                newCluster = {"author_id":cluster["author_dblp_key"],
                              "authorship_Records":[]}

                #print(cluster)
                for record in cluster["authorship_records"]:


                    newRecord = {"paper_id": record["publication_dblp_key"],
                                "position": record["author_position"]}
                    newCluster["authorship_Records"].append(newRecord)

                newBlock["Clusters"].append(newCluster)

            new_json[newBlock["Block_ID"]] = newBlock
    with open(outputfile, "w") as f:
        json.dump(new_json, f, indent=4)


if __name__ == "__main__":
    PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
    input_path = PROJECT_ROOT /"data"/"OriginalData"/"disambiguation_data.json"
    output_path = PROJECT_ROOT /"data"/"NewJSONFormatData"/"dblp_cluster_full_final.json"
    transformJSON_DBLP_Cluster(input_path,output_path)