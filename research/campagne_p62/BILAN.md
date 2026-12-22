# P62 · frontières économiques locales

**Piste abandonnée selon le filtre préenregistré.** Aucun modèle de remise supplémentaire n’a été entraîné. S11 reste la référence à 2,90427 sur Kaggle et 2,99084 en développement.

Dans chaque train externe, le diagnostic estime un écart de log-prix à une référence hiérarchique marque–modèle–année. Il agrège cet écart par cellule géographique de 0,01°, avec rétrécissement et au moins cinq annonces. Une différence d’au moins 0,15 entre cellules adjacentes définit une frontière candidate. Les remises et résidus de validation ne servent qu’à mesurer les différences après cette définition.

Sur les cinq plis 220319, 2 878 paires de négociables de vendeurs différents relient des cellules adjacentes à moins de 3 km. Parmi elles, 722 traversent une frontière candidate et 2 156 une autre limite de cellule. Le support commun contient 573 paires de frontière et 1 405 autres, dans huit villes. Après standardisation par pli, ville, distance, écart de prix, type de vendeur et ancienneté, la différence moyenne d’écart absolu des résidus, frontière moins témoin, vaut **−0,35029 point**. Les différences par pli valent −1,17523 / −0,18419 / −0,08506 / +0,40657 / −0,43797. Un seul pli sur cinq va dans le sens attendu. Sans Casablanca, la différence devient +0,01690, ce qui montre l’influence de cette ville.

La piste ne franchit pas le filtre de stabilité. Les paires partagent des annonces et les cellules dépendent du découpage géographique. Le contraste ne mesure pas un gain de MAE et ne démontre pas l’absence de toute frontière économique. Aucun ajustement de seuil après résultat.

[Protocole](PROTOCOLE.md) · [Résultats](results.json) · [Code](diagnostic.py). Calcul principal 12,1 secondes. Seul le train officiel et les OOF S11 archivées sont utilisés. Les partitions de confirmation, S11 et les anciennes soumissions restent intacts. Aucun envoi ni opération Git.
