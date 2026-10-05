import itertools

from jarowinkler import *
from Levenshtein import distance



#Hilfsmethoden


# Ngrams

def get_ngrams(text, n):
    if text is None:
        return set()
    words = text.lower().split()
    return {" ".join(words[i:i+n]) for i in range(len(words) - n + 1)}


def get_multiple_ngrams(text,n_list):
    ngrams = set()
    for n in n_list:
        ngrams.update(get_ngrams(text, n))
    return ngrams


def get_char_ngrams(text, n, remove_spaces=False):
    text = text.lower()
    if remove_spaces:
        text = text.replace(" ", "")
    return [text[i:i+n] for i in range(len(text) - n + 1)]


def get_multiple_char_ngrams(text, n_list):
    ngrams = set()
    for n in n_list:
        ngrams.update(get_char_ngrams(text, n))
    return ngrams

def jaccard(a,b): #Bekommt zwei Sets übergeben

    len_intersection = len(a.intersection(b))
    len_union = len(a.union(b))

    if len_union==0:
        return 0
    coef = len_intersection/len_union

    return coef



#Years-----------------------------------------------------------------------

def year_difference(data_paper,meta_data):


    year1 = data_paper[meta_data["paperID_1"]]["year"]
    year2 = data_paper[meta_data["paperID_2"]]["year"]

    return  abs(year1 - year2)


def year_1(data_paper,meta_data):
    return data_paper[meta_data["paperID_1"]]["year"]

def year_2(data_paper,meta_data):
    return data_paper[meta_data["paperID_2"]]["year"]






#Authors-----------------------------------------------------------------



def get_authors(data_paper,meta_data):

    return (
        data_paper[meta_data["paperID_1"]]["authors"][meta_data["position_1"]],
        data_paper[meta_data["paperID_2"]]["authors"][meta_data["position_2"]],
    )

def getNames(authors):
    names = []
    for author in authors:
        names.append(author["author_name"])

    return names


def getForename(nameString):
    return nameString.split()[0]


def exact_same_forename(data_paper,meta_data):

    authors = get_authors(data_paper,meta_data)
    names = getNames(authors)

    forename1 = getForename(names[0])
    forename2 = getForename(names[1])

    return 1 if forename1==forename2 else 0


def name_JaroWinkler(data_paper, meta_data):
    authors = get_authors(data_paper, meta_data)
    names = getNames(authors)
    return jarowinkler_similarity(names[0],names[1])



def name_Jaro(data_paper, meta_data):
    authors = get_authors(data_paper, meta_data)
    names = getNames(authors)
    return jaro_similarity(names[0],names[1])

#Citations----------------------------------------------------------------------------------------------------

def get_reference_IDs(references):
    references_IDs = []

    for ref in references:
        references_IDs.append(ref["paper_id"])
    return references_IDs



def cite_each_other(data_paper,meta_data):

    aliases = data_paper[meta_data["paperID_1"]]["citation_id"] + data_paper[meta_data["paperID_2"]]["citation_id"] #Sammelt die IDs unter denen ein Paper bekannt ist

    references = data_paper[meta_data["paperID_1"]]["references"] + data_paper[meta_data["paperID_2"]]["references"]
    references_IDs = get_reference_IDs(references)




    for alias in aliases:
        if alias in references_IDs:
            return 1

    return 0


def absolut_together_cited_papers(data_paper,meta_data):

    ref_1 = set(get_reference_IDs(data_paper[meta_data["paperID_1"]]["references"]))
    ref_2 = set(get_reference_IDs(data_paper[meta_data["paperID_2"]]["references"]))
    intersection =  ref_1.intersection(ref_2)

    return len(intersection)

def cited_papers_jaccard(data_paper,meta_data):
    ref_1 = set(get_reference_IDs(data_paper[meta_data["paperID_1"]]["references"]))
    ref_2 = set(get_reference_IDs(data_paper[meta_data["paperID_2"]]["references"]))

    return jaccard(ref_1,ref_2)



#
def citation_data_avaiable(data_paper,meta_data): #Gibt 1 zurück wenn für beide Paper zitierte Paper vorliegen, ansonsten 0
    ref_1 = set(get_reference_IDs(data_paper[meta_data["paperID_1"]]["references"]))
    ref_2 = set(get_reference_IDs(data_paper[meta_data["paperID_2"]]["references"]))
    if len(ref_1) == 0 or len(ref_2) == 0:
        return 0
    return 1







def email_exact_match(data_paper,meta_data):

    return 0 #Feature kann nicht umgesetzt werden=>DBLP hat keine Emails



#Coauthors------------------------------------------------------------------


def getCoauthors(data_paper,meta_data):
    return (
        data_paper[meta_data["paperID_1"]]["authors"]  , # Autor wird später entfernt
         data_paper[meta_data["paperID_2"]]["authors"],
    )





def namesToInitials(names):

    new_names = []
    for name in names:
        split_name = name.split()
        initial = split_name[0][0]
        last_name = split_name[-1]
        new_names.append(initial+". "+last_name)
    return new_names




def number_shared_coauthors(data_paper, meta_data):

    coauthors = getCoauthors(data_paper, meta_data)
    coauthors_1 = coauthors[0].copy()
    coauthors_1.pop(meta_data["position_1"])

    coauthors_2 = coauthors[1].copy()
    coauthors_2.pop(meta_data["position_2"])




    names1 = getNames(coauthors_1)
    names1_initials = namesToInitials(names1)

    names2 = getNames(coauthors_2)
    names2_initials = namesToInitials(names2)


    counter = 0

    names2_initials_copy = names2_initials.copy()


    for name1 in names1_initials:
        for name2 in names2_initials_copy:
            if name1 == name2:
                #print(name1 + " "+name2)
                counter+=1
                names2_initials_copy.remove(name2)#Removt ein einziges Element=>Kein Problem wenn mehrmals der gleiche Name vorkommt
                break
    return counter




def name_dict(name):
    #Idee anfertigen von Dictionary mit verschiedenen Arten von Permutationen
    #Zudem Informationen über Namen # z.B. ob er nur ein Initial als Vornamen hat

    #Attribut 1: Original Name

    #Attribut 2: Vorname ist ein Initial? - BOOL

    #Attribut 3: Name in Inital Version

    #Attribut 4: Liste mit Namensumstellungen (Nur wenn Vorname kein Initial??)

    name_dict = {"original_name":name,
                 "initals_name":namesToInitials([name])[0],
                  }

    split_name = name.split()
    name_dict["forename_is_initial"] = split_name[0][-1]=="."



    #Permuationen
    perm_list_temp = list(itertools.permutations(split_name))

    perm_list = [" ".join(inner) for inner in perm_list_temp] #Alle Permutationen => Fakultativ viele
    #(n!)^2 viele Vergleiche =>Zu viel?!
    #Welche Permutationen sollen alles betrachtet werden??
    #print(perm_list)
    name_dict["permuations"]= perm_list

    return name_dict








def number_shared_coauthors_2(data_paper, meta_data):
    #coauthors = getCoauthors(data_paper, meta_data)

    jarowinkler_limit_Konstante = 0.85 #Magic Number die angibt wie ähnlich zwei CoAuthor Namen sein müssen, damit sie als identische Person aufgefasst werden
    #Evtl am Wert rumdrehen



    coauthors_1 = (meta_data["co_author_dict"][meta_data["paperID_1"]]).copy()#Liste mit name_dicts

    coauthors_1.pop(meta_data["position_1"])

    coauthors_2 = (meta_data["co_author_dict"][meta_data["paperID_2"]]).copy()
    coauthors_2.pop(meta_data["position_2"])

    #names1 = getNames(coauthors_1)
    #names1_name_dicts = [name_dict(name) for name in names1]

    #names2 = getNames(coauthors_2)
    #names2_name_dicts = [name_dict(name) for name in names2]


    counter = 0
    for name1 in coauthors_1:
        #match_flag = False  # Stellt sicher das nur ein Match pro Name gefunden wird
        match_flag = False
        for name2 in coauthors_2:

            if match_flag ==True:
                break

            if name1["forename_is_initial"] or name2["forename_is_initial"]:
                if name1["initals_name"] ==name2["initals_name"]:
                    counter+=1
                    match_flag = True
                    break

                if distance(name1["initals_name"],name2["initals_name"])<2: # Distanz ist Levenstein Distanz # Weitere Vergleiche hinzufügen
                    counter += 1
                    match_flag = True
                    break







            for perm_1 in name1["permuations"]:
                for perm_2 in name2["permuations"]:

                    if distance(perm_1,perm_2)<2 or jaro_similarity(perm_1,perm_2)>jarowinkler_limit_Konstante:
                        counter+=1
                        match_flag = True
                        break


                if match_flag == True:
                    break


    return counter





#Methoden erzeugt für ein übergebendes Paper eine Liste mit den Namen Permutationen aller Co-Autoren(auch des Autor selbst, der später gefiltert wird)
#
def getCoAuthorDictList(data_paper,paperID):
    autoren = getNames(data_paper[paperID]["authors"])

    autoren_dicts = [name_dict(author) for author in autoren]

    return autoren_dicts







#Titles----------------------------------------------------------------

def get_titles(data_paper,meta_data):
    return (
        data_paper[meta_data["paperID_1"]]["title"],
        data_paper[meta_data["paperID_2"]]["title"],
    )


def titles_1_3_ngram(data_paper,meta_data):

    titles = get_titles(data_paper,meta_data)


    ngram_1 = get_multiple_ngrams(titles[0],[1,2,3])
    ngram_2 = get_multiple_ngrams(titles[1],[1,2,3])


    sim = jaccard(ngram_1,ngram_2)
    return sim

def titles_char_2_4_ngram(data_paper,meta_data):

    titles = get_titles(data_paper,meta_data)
    ngram_1 = get_multiple_char_ngrams(titles[0],[2,3,4])
    ngram_2 = get_multiple_char_ngrams(titles[1],[2,3,4])


    sim = jaccard(ngram_1,ngram_2)
    return sim




#Affiliations--------------------------------------------------------------------------------------------
#Affiliations selbst sind Listen

def get_affiliations(data_paper,meta_data):
    authors = get_authors(data_paper,meta_data)

    return (
        authors[0]["affiliation"],
        authors[1]["affiliation"]

    )




#Prüft ob die Affiliation-Strings identisch sind
#Bzw. ob es zwischen den beiden Affiliation-Listen ein exaktes Match gibt
def affiliation_exact_match(data_paper,meta_data):

    affiliations = get_affiliations(data_paper,meta_data)

    for af1 in affiliations[0]:
        for af2 in affiliations[1]:
            if af1 == af2:
                return 1


    return 0

#Da Affiliations auch identisch sein können wenn die Strings unterschiedlich sind("Universität Trier" vs "University of Trier")
#Wird auch die Ähnlichkeit der Affiliations angegeben
#Da es sich bei den Affiliations um Listen handelt wird der maximale Wert ausgegeben
def affiliation_similarity(data_paper,meta_data):

    affiliations = get_affiliations(data_paper,meta_data)

    similarity = 0

    for af1 in affiliations[0]:
        for af2 in affiliations[1]:
            #Hier die Logik einfügen
            sim = 6
            if sim>similarity:
                similarity = sim


    return 0



#Höchster erzielter Jaccard Wert von 1_3 Ngrammen
def affiliation_1_3_ngram(data_paper,meta_data):

    affiliations = get_affiliations(data_paper,meta_data)


    ngrams_1 = []
    for af in affiliations[0]:
        ngrams_1.append(get_multiple_ngrams(af,[1,2,3]))

    ngrams_2 = []
    for af in affiliations[1]:
        ngrams_2.append(get_multiple_ngrams(af,[1,2,3]))




    similarity = 0

    for ng1 in ngrams_1:
        for ng2 in ngrams_2:

            sim = jaccard(ng1,ng2)
            if sim>similarity:
                similarity = sim


    return similarity


def affiliation_similarity_jaroWinkler(data_paper, meta_data):
    affiliations = get_affiliations(data_paper, meta_data)

    similarity = 0

    for af1 in affiliations[0]:
        for af2 in affiliations[1]:

            sim = jarowinkler_similarity(af1, af2)
            if sim > similarity:
                similarity = sim

    return similarity




#Venues--------------------------------------------------------------------------------------------
def get_streams(data_paper,meta_data):

    return (
        data_paper[meta_data["paperID_1"]]["stream"],
        data_paper[meta_data["paperID_2"]]["stream"],
    )

def venue_exact_match(data_paper,meta_data):

    streams = get_streams(data_paper,meta_data)

    for stream1 in streams[0]:
        for stream2 in streams[1]:
            if stream1 == stream2:
                return 1


    return 0

#Prototyp
def venue_similarity(data_paper,meta_data):
    streams = get_streams(data_paper, meta_data)

    similarity = 0

    for stream1 in streams[0]:
        for stream2 in streams[1]:

            sim = 6
            if sim>similarity:
                similarity = sim


    return similarity


def venue_similarity_1_3_ngram(data_paper, meta_data):
    streams = get_streams(data_paper, meta_data)

    ngrams_1 = []
    for stream1 in streams[0]:
        ngrams_1.append(get_multiple_ngrams(stream1, [1, 2, 3]))

    ngrams_2 = []
    for stream2 in streams[1]:
        ngrams_2.append(get_multiple_ngrams(stream2, [1, 2, 3]))

    similarity = 0

    for ng1 in ngrams_1:
        for ng2 in ngrams_2:

            sim = jaccard(ng1, ng2)
            if sim > similarity:
                similarity = sim

    return similarity


def venue_similarity_jaroWinkler(data_paper, meta_data):
    streams = get_streams(data_paper, meta_data)



    similarity = 0

    for stream1 in streams[0]:
        for stream2 in streams[1]:

            sim = jarowinkler_similarity(stream1, stream2)
            if sim > similarity:
                similarity = sim

    return similarity

