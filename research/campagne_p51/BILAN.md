# P51 · Diagnostic des structures restantes

## Décision

Conserver S11, à 2,90427 sur Kaggle et 2,99084 en développement. Aucun entraînement, aucune soumission et aucune opération Git. Deux hypothèses spatiales méritent un test contrôlé. Une troisième piste sur la disponibilité des champs reste exploratoire et de priorité inférieure. Aucun gain futur n’est établi.

## Méthode

Les 5 000 annonces du train officiel et les OOF archivées S9/S11 de P45 sur 220319 sont alignées par identifiant et pli. Les scripts vérifient l’empreinte du train et excluent `n_messages`. Les cibles ne servent qu’aux statistiques descriptives et à la reconstruction de la règle historique déjà évaluée. Les voisins de cette règle viennent des autres plis, de la même ville et d’un autre vendeur. Les paires de diagnostic sont dans le même pli externe et entre vendeurs différents. Les réserves 8173 et 9029 n’ont été ni ouvertes ni recalculées.

Les corrélations de paires sont symétrisées. Plusieurs paires partagent une annonce et ne sont pas indépendantes. Les contrastes conditionnels comparent les médianes des résidus dans les cellules pli × ville × type de vendeur × ancienneté × km absent × classe de prix, avec au moins trois lignes de chaque côté. Les poids sont le minimum des deux effectifs. Ce sont des descriptions après observation, sans preuve causale ni validation prédictive indépendante.

## Pourquoi la géographie aide

| Groupe | n | MAE S9 | MAE S11 | Gain |
|---|---:|---:|---:|---:|
| Toutes | 5 000 | 3,09992 | 2,99084 | 0,10908 |
| Particuliers | 2 957 | 3,50809 | 3,34310 | 0,16499 |
| Professionnels | 2 043 | 2,50913 | 2,48099 | 0,02815 |
| Km absent | 816 | 5,65121 | 5,51447 | 0,13674 |
| Anciens négociables sans km | 492 | 6,53854 | 6,35596 | 0,18258 |

S11 utilise jusqu’à vingt voisins négociables à moins de 0,04° dans la même ville. La correction régularisée rapproche la moyenne locale de la moyenne de ville. La reconstruction de cette règle concorde à 4 × 10⁻¹⁵ près. Sur 3 794 négociables, 3 788 ont des voisins, mais 92 seulement ont un voisin d’un autre vendeur aux coordonnées exactement identiques. La contribution absolue moyenne de ces voisins identiques est 0,00253 point de correction, contre 0,74142 pour les autres. Le signal n’est donc pas principalement une répétition de coordonnées exactes.

À distance strictement comprise entre 0 et 0,01°, les 3 656 paires du même pli donnent une corrélation des résidus S9 de 0,198 et S11 de 0,121. Entre 0,03° et 0,06°, elle est proche de zéro. À ville, type de vendeur, ancienneté, disponibilité du km et classe de prix identiques, 384 paires proches subsistent. La corrélation S11 par pli vaut 0,137, 0,260, 0,035, 0,365 et 0,165. Cela soutient une dépendance locale résiduelle, sans identifier sa cause. Les prix, les pratiques de publication et la composition locale peuvent contribuer ensemble.

Les 492 anciens négociables sans km concentrent 20,91 % de l’erreur S11. Leur MAE élevée ne prouve pas qu’une correction systématique soit possible. Les erreurs de signe opposé peuvent se compenser et la MAE dépend de la médiane.

## Information perdue et pistes écartées

La normalisation des unités de prix et de cylindrée peut faire disparaître la forme brute de saisie si elle n’est pas conservée. Sur les négociables, seulement 56 ont un prix brut inférieur à 1 000, sans cellule comparable suffisamment fournie dans ce diagnostic. Les prix ronds et les km arrondis ne montrent pas de contraste médian stable sur cinq plis. Les motifs de données manquantes sont au nombre de 109 sur huit champs. La disponibilité du coloris a un contraste médian conditionnel positif sur cinq plis, mais la différence de MAE change de signe. Une colonne manquante ne signifie pas que la caractéristique est absente du véhicule. Les valeurs manquantes et leur encodage sont déjà partiellement exploités par le pipeline.

Le rang du prix dans le stock du vendeur est calculable pour 1 279 négociables professionnels avec au moins cinq autres annonces d’apprentissage. Les quartiles extrêmes ne possèdent pas de support commun suffisant dans les cellules de contrôle choisies. Aucun signal conditionnel exploitable n’est établi. Ne pas prioriser cette piste.

## Hypothèses proposées, sans entraînement

1. **Résidu spatial conditionnel**, priorité haute. Une partie du résidu S11 reste corrélée à faible distance, même après rapprochement des caractéristiques grossières. Comparer S11 à une correction locale des résidus de S11 obtenus par validation interne entièrement reconstruite. Exclure le vendeur de la requête, conserver les prix fermes, geler rayon et régularisation avant le test. Chaque résidu de référence doit provenir d’un modèle qui n’a pas vu la cible de la requête externe. Mesurer gain par pli, par ville et par vendeur. Coût moyen à élevé à cause de la reconstruction imbriquée.
2. **Distribution locale des concessions**, priorité intermédiaire. La corrélation spatiale du seuil Y ≤ 0,3 %, après centrage dans les cellules descriptives, vaut 0,006, 0,220, 0,060, 0,264 et 0,187 sur 81, 63, 67, 82 et 88 paires proches. P42 apprenait des seuils globaux et S11 utilise une moyenne locale. Tester une distribution locale des remises régularisée vers la distribution de ville, puis sa médiane conditionnelle, avec et sans masse à 0,3 %. Construire toute référence dans le train externe et contrôler la calibration. Les petits effectifs et le centrage rendent ces corrélations fragiles. Coût faible à moyen si les OOF de base sont réutilisées sans fuite.
3. **Disponibilité conjointe du coloris**, priorité basse. Sur 795 négociables sans coloris, MAE S11 3,289 contre 3,309 pour les 2 999 autres. Les différences de médianes résiduelles ajustées par cellules valent +0,200, +0,199, +0,556, +0,794 et +0,209 point. L’effet est surtout comparable lorsque le km est connu. Tester une interaction préspécifiée coloris manquant × groupe de complétude dans un seul composant, contre le même modèle avec indicateurs séparés. Une modalité manquante est déjà encodable et les gains MAE ne sont pas stables. Coût moyen, arrêter si le pilote ne montre pas de signal.

Les deux premières pistes sont des alternatives proches, à comparer séparément. Aucune recherche de poids ou de paramètres n’est proposée. Utiliser uniquement les plis de développement, puis prévoir une confirmation distincte après autorisation. P1 avait déjà étudié les formats bruts des unités, P15 les politiques sur les champs manquants et P36 les interactions liées au km absent. La troisième piste est donc proche de travaux existants et peu prioritaire. Aucun objectif de 2,50 n’est démontré par ces observations.

## Historique et reproduction

P0–P6 ont étudié les variables, erreurs, prix nets et texte. P7–P20 ont exploré modèles locaux, imputation du km, régimes, valorisation, corrections et diversification. P21–P32 ont comparé probabilités, modèles, ensembles et régularisation. P33–P42 ont examiné cohérence technique, modèles directs, courbes et seuils. P43–P46 ont établi et confirmé la règle géographique. P47 a testé la proximité économique et vendeur/km, P48 les centres et densités, P49 le temps et P50 les fragments de version. Les nouvelles propositions se distinguent de ces règles par les résidus strictement imbriqués, la distribution spatiale ou la disponibilité conjointe. Voir [l’historique](../HANDOVER.md) et les bilans [P43](../campagne_p43_geographie/BILAN.md), [P47](../campagne_p47/BILAN.md), [P48](../campagne_p48/BILAN.md), [P49](../campagne_p49/BILAN.md), [P50](../campagne_p50/BILAN.md).

Depuis la racine, exécuter `python -B -m research.campagne_p51.diagnostic`, puis `python -B -m research.campagne_p51.controles` et `python -B -m research.campagne_p51.seuils_spatiaux`. Les résultats sont dans [diagnostic.json](diagnostic.json), [controles.json](controles.json) et [seuils_spatiaux.json](seuils_spatiaux.json). Aucun modèle n’est ajusté par ces scripts.
