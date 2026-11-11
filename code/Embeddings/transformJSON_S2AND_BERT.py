#Benötigt Signaturen nach Paper sortiert, vefügbar aus der JSON_S2AND_Paper file

import json




def S2AND_Papers_to_BERT_with_Signatures( inputfile_Paper, inputfile_Signaturen, outputfile):


    with open(inputfile_Paper, 'r') as file, open(inputfile_Signaturen, 'r') as file_SIG:
        data = json.load(file)
        counter = 0
        data_SIG = json.load(file_SIG)


        new_json = {}
        for key in data:

            new_element = {"paper_id": data[key]["paper_id"], "title": data[key]["title"], "year": data[key]["year"],
                           "abstract": data[key]["abstract"]}


            new_stream = data[key]["journal_name"]
            if new_stream is None:
                new_stream = data[key]["venue"]
            new_element["stream"] =[new_stream]


            author_names = []


            #new_authors = sorted(data[key]["authors"], key=lambda x: x["position"])
            for author in data[key]["authors"]:
                author_names.append(author["author_name"])
            new_element["authors"] = author_names


            affiliations = set()
            if key in data_SIG: # Fügt Signaturen aus bearbeiter Signatur File hinzu
                for author in data_SIG[key]:
                    for affil in author["author_info"]["affiliations"]:
                        affiliations.add(affil)

            new_element["matched_affiliations"] = list(affiliations)









            new_json[data[key]["paper_id"]] = new_element

    # print(json.dumps(new_json,indent=4))
    with open(outputfile, "w") as f:
        json.dump(new_json, f, indent=4)

S2AND_Papers_to_BERT_with_Signatures("data/kisti_papers.json","data/kisti_signatures_PAPERID.json","data/kisti_paper_BERT.json")