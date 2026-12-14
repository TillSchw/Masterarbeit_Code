import json
from pathlib import Path



def transformJSON_DBLP_Paper(inputfile,outputfile):
    with open(inputfile, 'r') as file:
        data = json.load(file)
        counter = 0
        new_json = {}
        for element in data:
            #print(element_json)
            #print(data[element_json])
            #element = key

            new_element = {}

            new_element["paper_id"] = data[element]["publication_dblp_key"]
            new_element["title"] = data[element]["title"]
            new_element["year"] = data[element]["year"]
            #new_element["abstract"] = data[element]["abstract"] # Urheberrecht Probleme
            new_element["citation_id"] = data[element]["omid_list"]
            new_element["stream"] = data[element]["streams"]


            author_counter = 0
            new_authors = []
            for author in data[element]["authors"]:
                #print (author)
                new_author = {}
                new_author["position"]=author_counter
                new_author["author_name"]=author["name"]

                new_affiliations = []
                for affiliation in author["matched_affiliations"]:
                    new_affiliations.append(affiliation["institution_name"])
                new_author["affiliation"] = new_affiliations
                if new_affiliations:
                    new_author["affiliation_data_available"]=True
                else:
                    new_author["affiliation_data_available"] = False


                new_authors.append(new_author)

                author_counter+=1
            new_element["authors"]=new_authors

            new_references = []
            for paper in data[element]["reference_list"]:
                new_paper = {"paper_id":paper["omid"],
                             "paper_id_dblp_key":paper["publication_dblp_key"],
                             "title":paper["title"]
                              }
                new_references.append(new_paper)
            new_element["references"] = new_references

            new_json[data[element]["publication_dblp_key"]] = new_element






    #print(json.dumps(new_json,indent=4))
    with open(outputfile, "w") as f:
        json.dump(new_json, f, indent=4)


if __name__ == "__main__":
    PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
    input_path = PROJECT_ROOT /"data"/"OriginalData"/"publication_metadata.json"
    output_path = PROJECT_ROOT /"data"/"NewJSONFormatData"/"dblp_paper_full_final.json"
    #inputfile = "data/publication_metadata_full.json"

    #outputfile = "data/dblp_paper_full.json"
    transformJSON_DBLP_Paper(input_path,output_path)