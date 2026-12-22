# P20-A — diagnostic de la première tentative

La première exécution s’est arrêtée au contrôle de parité S5 au pli 1. La reconstitution locale témoin différait de la fonction historique de **1,85241 point**; ces prédictions n’ont pas été retenues et aucun bilan OOF n’a été produit.

Le diagnostic Ridge a ensuite isolé un écart d’environ `3.7e-5` dans le résidu auxiliaire : la première version calculait la cible nette comme `log(P) + log1p(−Y/100)`, alors que le témoin historique applique `log(P * (1−Y/100))`. Elles sont algébriquement égales mais l’ordre des opérations flottantes provoque un faible changement à l’entrée du HGB; le modèle arborescent peut amplifier ce changement via ses seuils et ses bins.

Correction de méthode, sans changer les réglages du modèle : le témoin S5 est désormais produit directement par le lanceur historique. Les variantes B/C utilisent l’expression du prix net dans le même ordre que le témoin; leurs composantes A et B gardent leurs formules distinctes. Les artefacts partiels de cette tentative ne sont pas présentés comme résultats valides; l’échec est archivé ici. Les fichiers historiques P19/P12 et les soumissions ne sont pas modifiés.
