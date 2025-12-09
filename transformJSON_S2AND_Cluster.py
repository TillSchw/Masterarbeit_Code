import json

from IPython.core.release import author


def transformCluster(inputfile_Cluster,inputfile_Signaturen,outputfile):
    with open(inputfile_Cluster, 'r') as file1, open(inputfile_Signaturen, 'r') as file2 :
        data_Cluster = json.load(file1)
        data_Signaturen = json.load(file2)
        counter = 0
        new_json = {} # Weicht vom DBLP Muster ab, da hier ein DICT und keine Liste für die äußere Umklammerung gewählt wird
        for cluster_key in data_Cluster:

            Block_name = cluster_key.split("_")[0]


            record_list = []

            for signature_id in data_Cluster[cluster_key]["signature_ids"]:
                record={"paper_id":data_Signaturen[str(signature_id)]["paper_id"],
                        "position":data_Signaturen[str(signature_id)]["author_info"]["position"],
                }
                record_list.append(record)


            authorID = data_Signaturen[str(signature_id)]["author_id"]



            if Block_name not in new_json:
                new_json[Block_name]={
                    "Block_ID":Block_name,
                    "OriginalBlock":record_list,
                    "Clusters":[{"author_id":authorID,
                                "authorship_Records":record_list}]
                }


            else:
                new_json[Block_name]["OriginalBlock"].extend(record_list)
                new_json[Block_name]["Clusters"].append({"author_id":authorID,
                                "authorship_Records":record_list}


                )

    with open(outputfile, "w") as f:
        json.dump(new_json, f, indent=4)



transformCluster("data/kisti_clusters.json","data/kisti_signatures.json","output_Cluster.json")

