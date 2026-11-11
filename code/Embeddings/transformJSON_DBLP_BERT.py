import json

#Was wird benötigt
#Title
#Autoren
#Venue
#Affiliations
#Concepts(Möglich)



def transformJSON_DBLP_BERT(inputfile,outputfile):
    print("FUNKTION Embeddings WIRD AUSGEFÜHRT")
    with open(inputfile, 'r') as file:
        data = json.load(file)

        length = len(data)
        counter = 0
        new_json = {}
        for element in data:
            counter+=1

            if(counter%1000==0):
                print(str(counter)+" of " + str(length))
            #print(element_json)
            #print(data[element_json])
            #element = key

            new_element = {}

            new_element["paper_id"] = data[element]["publication_dblp_key"]
            new_element["title"] = data[element]["title"]
            new_element["year"] = data[element]["year"]
            new_element["abstract"] = data[element]["abstract"] #Wird bei Embeddings verwendet
            #new_element["citation_id"] = data[element]["omid_list"]
            new_element["stream"] = data[element]["streams"]



            new_authors = []
            matched_affiliations = set()#Sets um Duplikate zu vermeiden
            raw_affiliations = set()

            for author in data[element]["authors"]:
                #print (author)
                new_authors.append(author["name"])
                #print(author)
                #Wenn Afil nicht vorhanden=>null
                for matched_afil in author["matched_affiliations"]:
                    matched_affiliations.add(matched_afil["institution_name"])
                raw_affiliations.add(author["raw_affiliation_string"])
            new_element["authors"]=new_authors

            #ToDo Hier Code um Doppelungen zu vermeiden
            #Set anstelle von Liste verwenden
            new_element["matched_affiliations"] = list(matched_affiliations)
            new_element["raw_affiliation_strings"] = list(raw_affiliations)


            new_json[data[element]["publication_dblp_key"]] = new_element






    #print(json.dumps(new_json,indent=4))
    with open(outputfile, "w") as f:
        json.dump(new_json, f, indent=4)

inputfile = "data/dblp_full_subset.json"

outputfile = "data/dblp_paper_full_BERT.json"
transformJSON_DBLP_BERT(inputfile,outputfile)