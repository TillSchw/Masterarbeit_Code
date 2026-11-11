import json
from pathlib import Path



def transformCluster(inputfile_Signaturen,outputfile):
    with  open(inputfile_Signaturen, 'r') as file :

        data_Signaturen = json.load(file)
        counter = 0
        new_json = {} # Weicht vom DBLP Muster ab, da hier ein DICT und keine Liste für die äußere Umklammerung gewählt wird

        dict_help = {}#Hilfs Dictionary hier wird zuerst eine ähnliche Struktur zu der endgültigen erzeugt, die dann später angepasst wird


        for signatur in data_Signaturen:
            signatur_block = data_Signaturen[signatur]["author_info"]["block"] #Hier nochmal block vs given_block überlegen
            author_id = data_Signaturen[signatur]["author_id"]
            if signatur_block not in dict_help:
                dict_help[signatur_block] = {"AllSignatures" : [signatur], "clusters": {author_id:[signatur] } }
            else:
                dict_help[signatur_block]["AllSignatures"].append(signatur)

                if author_id not in dict_help[signatur_block]["clusters"]:
                    dict_help[signatur_block]["clusters"][author_id] = [signatur]
                else:
                    dict_help[signatur_block]["clusters"][author_id].append(signatur)


        for block in dict_help:
            new_block = {
                "Block_ID": block,
                "OriginalBlock":[],
                "Clusters":[]

            }
            for signatur in dict_help[block]["AllSignatures"]:
                new_block["OriginalBlock"].append(
                    {
                        "paper_id":str(data_Signaturen[signatur]["paper_id"]),
                        "position":data_Signaturen[signatur]["author_info"]["position"]

                    }

                 )
            for cluster in dict_help[block]["clusters"]:

                new_cluster = {"author_id": cluster}
                new_cluster["authorship_Records"]=[]
                for signatur in dict_help[block]["clusters"][cluster]:
                    new_cluster["authorship_Records"].append(

                        {
                            "paper_id": str(data_Signaturen[signatur]["paper_id"]),
                            "position": data_Signaturen[signatur]["author_info"]["position"]

                        }

                    )


                new_block["Clusters"].append(new_cluster)



            new_json[block]=new_block




    with open(outputfile, "w") as f:
        json.dump(new_json, f, indent=4)


def transformCluster_ALT(inputfile_Cluster,inputfile_Signaturen,outputfile):
    with open(inputfile_Cluster, 'r') as file1, open(inputfile_Signaturen, 'r') as file2 :
        data_Cluster = json.load(file1)
        data_Signaturen = json.load(file2)
        counter = 0
        new_json = {} # Weicht vom DBLP Muster ab, da hier ein DICT und keine Liste für die äußere Umklammerung gewählt wird
        for cluster_key in data_Cluster:

            Block_name = cluster_key.split("_")[0] # Die Zeile funktioniert nur bei kisti!!!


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



if __name__ == "__main__":
    PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
    data_path_input = PROJECT_ROOT /"data"/"OriginalData"/"kisti_signatures.json"

    data_path_output = PROJECT_ROOT /"data"/"NewJSONFormatData"/"kisti_Cluster.json"

    transformCluster(data_path_input,data_path_output)

