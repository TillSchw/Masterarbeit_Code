Die 3 Dateien
transformJSON_DBLP_Cluster.py
transformJSON_DBLP_Paper.py
transformJSON_S2AND_Cluster.py
enthalten jeweils eine Methode, die als Input die Dateinamen der Ursprungsdatei(en)
und der Ausgabedatei übergeben bekommt. Das Handling sollte hier weitestgehend selbsterklärend sein

Die Transformation in
transformJSON_S2AND_Paper.py
besteht dahingegen aus 2 Schritten
1. Zuerst wird eine neue Version der Signatur-Datei erzeugt, in der die Signaturen nach Paper Gruppiert ist
(Methode: S2AND_Signaturen_grouped_by_paper_IDs)
2. Die Übertragung (und Anreicherungen mit Informationen aus den Signaturen) erfolgt dann mit der Methode:
S2AND_Papers_to_new_standard_with_Signatures
