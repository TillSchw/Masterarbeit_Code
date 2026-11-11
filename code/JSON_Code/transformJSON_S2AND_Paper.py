import json
from pathlib import Path
#ToDO:
#1. S2AND_Papers_to_new_standard und importAffiliationDataFromSignature in eine Funktion=>Keine Doppelung an Dateien #Erledigt!
#1.2 Das gleiche könnte man mit der Signatur Datei machen, die ist aber viel kleiner=>Dopplung ist nicht alzu teuer



def S2AND_Papers_to_new_standard(inputfile,outputfile): #Veraltete Funktion

    #Beibehalten
    #Title, ID, Year

    #Umändern:
    #Referenzen: Bis jetzt nur Schlüssel, in Zukunft mit Titel
    #
    #Autoren: Von Dict in Liste überführen
    with open(inputfile, 'r') as file:
        data = json.load(file)
        counter = 0
        new_json = {}
        for key in data:


            new_element = {"paper_id": data[key]["paper_id"], "title": data[key]["title"], "year": data[key]["year"],
                           "abstract": data[key]["abstract"]}

            #https://note.nkmk.me/en/python-dict-list-sort/
            new_authors = sorted(data[key]["authors"], key=lambda x:x["position"])
            for author in new_authors:
                author["affiliation_data_available"]=False
            new_element["authors"] = new_authors
            
            


            new_references = []
            old_references = data[key]["references"]
            if old_references is not None:
                for paperKEY in old_references:
                    #print(paperKEY)
                    new_reference = {}
                    new_reference["paper_id"] = paperKEY
                    new_reference["title"] = data[str(paperKEY)]["title"]

                    new_references.append(new_reference)
            new_element["references"] = new_references

            new_json[data[key]["paper_id"]] = new_element



    # print(json.dumps(new_json,indent=4))
    with open(outputfile, "w") as f:
        json.dump(new_json, f, indent=4)





#S2AND_Papers_to_new_standard("data/kisti_papers.json", "data/kisti_papers_NEW.json")

def S2AND_Signaturen_grouped_by_paper_IDs(inputfile,outputfile):
    with open(inputfile, 'r') as file:
        data = json.load(file)

        new_json = {}
        for key in data:

            keyInNewJSON = str(data[key]["paper_id"])
            if keyInNewJSON in new_json.keys():
                new_json[keyInNewJSON].append(data[key])

            else:
                new_json[keyInNewJSON] = [data[key]]






    #Sortiert nach Position
    #Nicht alle Positionen in Signaturen vorhanden!
    for key in new_json:
        new_json[key] = sorted(new_json[key],key=lambda x:x["author_info"]["position"])
        # new_json[key] = sorted(new_json[key],key=lambda x:x["paper_id"])





    # print(json.dumps(new_json,indent=4))
    with open(outputfile, "w") as f:
        json.dump(new_json, f, indent=4)


#S2AND_Signaturen_grouped_by_paper_IDs("data/kisti_signatures.json","data/kisti_signatures_PAPERID.json")


def importAffiliationDataFromSignature(inputfile_Signaturen,inputfile_Paper,outputfile): #Veraltet
    with open(inputfile_Signaturen, 'r') as file1, open(inputfile_Paper, 'r') as file2:
        data_Sig = json.load(file1)
        data_Paper = json.load(file2)

        counter = 0
        #new_json = {}
        for key in data_Paper:
            if key in data_Sig:
                for author in data_Sig[key]:
                    position = author["author_info"]["position"]
                    author2 = data_Paper[key]["authors"][position]
                    author2["affiliation_data_available"] = True # Gibt an ob eine Signatur in der Liste vorhanden ist
                    author2["affiliation"]=author["author_info"]["affiliations"]

    with open(outputfile, "w") as f:
        json.dump(data_Paper, f, indent=4)


#importAffiliationDataFromSignature("data/kisti_signatures_PAPERID.json","data/kisti_papers_NEW.json","data/kisti_papers_NEW_2.json")


def S2AND_Papers_to_new_standard_with_Signatures( inputfile_Paper, inputfile_Signaturen, outputfile):
    # Beibehalten
    # Title, ID, Year

    # Umändern:
    # Referenzen: Bis jetzt nur Schlüssel, in Zukunft mit Titel
    #
    # Autoren: Von Dict in Liste überführen

    with open(inputfile_Paper, 'r') as file, open(inputfile_Signaturen, 'r') as file_SIG:
        data = json.load(file)
        counter = 0
        data_SIG = json.load(file_SIG)


        new_json = {}
        for key in data:

            new_element = {"paper_id": data[key]["paper_id"], "title": data[key]["title"], "year": data[key]["year"],
                           "abstract": data[key]["abstract"], "citation_id":[data[key]["paper_id"]]}


            new_stream = data[key]["journal_name"]
            if new_stream is None:
                new_stream = data[key]["venue"]
            new_element["stream"] =[new_stream]


            # https://note.nkmk.me/en/python-dict-list-sort/
            new_authors = sorted(data[key]["authors"], key=lambda x: x["position"])
            for author in new_authors:
                author["affiliation_data_available"] = False
                author["signature_available"] = False
                author["affiliation"]=[]
            new_element["authors"] = new_authors

            if key in data_SIG: # Fügt Signaturen aus bearbeiter Signatur File hinzu
                for author in data_SIG[key]:
                    position = author["author_info"]["position"]
                    author2 = data[key]["authors"][position] #Funktioniert das weil das ein Pointer ist? Warum ändere ich nicht den Wert im new_element?? Aber funktioniert, also besser nicht anfassen
                    author2["signature_available"] = True
                    author2["affiliation"] = author["author_info"]["affiliations"]

                    if author2["affiliation"]: #Checkt ob bei der Signatur affiliation Data dabei war
                        #Vielleicht nur nur Affiliation Data übertragen wenn Werte vorhanden sind?
                        author2["affiliation_data_available"] = True # Gibt an ob eine Signatur in der Liste vorhanden ist







            new_references = []
            old_references = data[key]["references"]
            if old_references is not None:
                for paperKEY in old_references:
                    # print(paperKEY)
                    new_reference = {}
                    new_reference["paper_id"] = paperKEY
                    new_reference["title"] = data[str(paperKEY)]["title"]

                    new_references.append(new_reference)
            new_element["references"] = new_references

            new_json[data[key]["paper_id"]] = new_element

    # print(json.dumps(new_json,indent=4))
    with open(outputfile, "w") as f:
        json.dump(new_json, f, indent=4)

#S2AND_Papers_to_new_standard_with_Signatures("data/kisti_papers.json","data/kisti_signatures_PAPERID.json","data/kisti_Papers_Full.json")

if __name__ == "__main__":
    PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
    data_path_input_signatures = PROJECT_ROOT /"data"/"OriginalData"/"kisti_signatures.json"
    data_path_input_paper = PROJECT_ROOT /"data"/"OriginalData"/"kisti_papers.json"


    data_path_signatures_by_ID = PROJECT_ROOT /"data"/"OriginalData"/"kisti_signatures_by_Paper.json"

    data_path_output = PROJECT_ROOT /"data"/"NewJSONFormatData"/"kisti_Papers.json"

    #S2AND_Signaturen_grouped_by_paper_IDs(data_path_input_signatures,data_path_signatures_by_ID)

    S2AND_Papers_to_new_standard_with_Signatures(data_path_input_paper , data_path_signatures_by_ID,  data_path_output)