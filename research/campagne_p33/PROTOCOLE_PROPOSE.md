# P33 · protocole proposé, sous réserve d’autorisation

## Cadre

S9 reste figé. Sur les plis de développement 220319, reproduire la branche A originale de S8 avec `research/submission8/prepare.py`. Vérifier la parité de S8 et des poids sur un pli avant toute comparaison. Modifier uniquement A et calculer `S9 + 0,375 × (A_modifiée − A_originale)`. Les autres branches et P22 restent inchangés. Pour les lignes à prix ferme, conserver la règle de la branche A. Reconstruire les auxiliaires et les trois sous-plis du correcteur avec les graines historiques, dans chaque apprentissage. Toutes les transformations apprises sont ajustées dans les trains concernés.

## Variantes proposées

1. **Version** — appliquer les expressions régulières de `analyze.py` sur le texte disponible. Ajouter la cylindrée décimale, le nombre de portes, les marqueurs carburant et boîte, les indicateurs de présence et le nombre de marqueurs comparables. Comparer cette extraction seule, puis ajouter les écarts à la cylindrée normalisée et aux portes, ainsi que les indicateurs d’accord carburant et boîte. Un marqueur absent reste manquant. Aucun champ officiel n’est remplacé. Les règles sont imparfaites et seront figées avant calcul.

2. **Prix et usage** — calculer le prix normalisé par litre, rapporté à la médiane du couple marque-modèle. Repli marque puis global pour moins de dix comparables. Pour les lignes d’apprentissage, produire la référence dans cinq sous-plis. Comparer le ratio seul, puis ses produits avec `2018 − reg_year` et `km/(2019 − reg_year)` borné au dénominateur 1. Ajouter l’indicateur de km absent et laisser l’intensité manquante. Les années sont des repères relatifs aux données, pas des dates de vente.

3. **Équipements** — construire les comptes et indicateurs conjoints de cinq groupes fixes. Sécurité rassemble ABS, airbags, ESP. Aides à la conduite rassemble limiteur, régulateur, radar et caméra de recul. Confort rassemble climatisation, cuir, vitres électriques et verrouillage central. Numérique rassemble Bluetooth, GPS et ordinateur de bord. Le dernier groupe rassemble jantes et toit ouvrant. Comparer comptes par groupe, puis indicateurs de présence conjointe des options de chaque groupe. Éviter les signatures exactes et l’apprentissage d’un dictionnaire de groupes sur les cibles.

## Évaluation

Prévoir un premier écran sur les plis 2 et 4, puis les cinq plis pour les variantes prometteuses. Sur deux plis, ne poursuivre que si le gain moyen est positif et aucun pli ne perd plus de 0,03. Ce filtre économique ne constitue pas une confirmation. Les deux versions d’une hypothèse sont comparées séparément à S9 et entre elles. Aucun mélange optimisé sur ces plis.

Rapporter pertes appariées, MAE par pli, segments anciens, km absent, vendeur et version, ainsi que 5 000 tirages bootstrap appariés par vendeur avec correction pour les variantes évaluées. Critères de sélection sur cinq plis, gain ≥ 0,03, au moins quatre plis favorables et borne corrigée positive. Les plis 220319 ont déjà été explorés. Toute confirmation sur de nouvelles partitions nécessitera une autorisation distincte. Ne pas consulter 8173 ni 9029.

Le coût futur doit être mesuré sur un pilote interne avant les cinq plis. Limiter chaque écran à deux plis et arrêter en cas de dépassement du budget accordé. Aucun calcul d’entraînement n’est autorisé par ce document.
