
import json
import sys
#Todo
#log(n) Lösung implementieren
#Funktionsweise testen(Fehler in Daten einbauen)


def SanityCheck(inputfile):
    #Mit der O(nlogn) Lösung
    with open(inputfile, 'r') as file:
        data = json.load(file)
        mismatch_counter = 0
        for key in data:
            authors = sorted(data[key]["authors"], key=lambda x:x["position"])
            for i in range(len(authors)):

                if i != authors[i]["position"]:
                    print("Mismatch:", i ,authors[i]["position"] )
                    mismatch_counter+=1
                #else:
                 #   print("Matching:", i ,authors[i]["position"] )
    print("Mismatch counter: ", mismatch_counter)

SanityCheck(sys.argv[1])


