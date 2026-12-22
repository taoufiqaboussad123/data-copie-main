# P75 — Correction quantile adaptative

## Décision

**Phase 1 terminée. Phase 2 non lancée.** Le rapport de prix étudié
n’apporte pas de signal conditionnel assez stable selon le filtre fixé.
S11 reste la référence à 2,90427 sur Kaggle. Aucun résultat de quantiles
0,55–0,70 n’a été mesuré.

## Historique vérifié

- [P53](../campagne_p53/BILAN.md) a testé la médiane locale de résidus
  géographiques strictement hors pli. Son gain global était faible et incertain.
- [P55](../campagne_p55/BILAN.md) a testé une correction médiane économique
  régularisée, ciblée sur les anciens négociables sans km. Les coefficients
  standardisés étaient nuls avec la pénalisation choisie. P55 a aussi repris
  P54 sur ce segment, avec un gain exploratoire.
- [P58](../campagne_p58/BILAN.md) a testé la correction médiane des résidus
  avec amplitude sélectionnée en interne. Les gains restaient très faibles.
- [P36](../campagne_p36/BILAN.md) a testé des courbes médianes économiques
  partagées et des interactions avec l’absence de km.
- [P72](../campagne_p72/BILAN.md) et [P73](../campagne_p73/BILAN.md)
  ont évalué P55 ciblé et P48 radial. La combinaison n’a pas satisfait les
  critères de confirmation de P73.

La sélection interne entre plusieurs niveaux de quantile de correction
locale n’a pas été identifiée sous cette formulation. Aucun bilan autonome
P74 n’a été trouvé dans les dossiers locaux consultés. L’exhaustivité de
son historique ne peut donc pas être attestée.

## Diagnostic des 492 annonces

Résidu = remise observée − prédiction S11. Une valeur positive indique une
sous-prédiction. La moyenne vaut **+1,3571** point, IC bootstrap vendeur
95 % [0,7009 ; 2,0277]. La médiane vaut **0,0000**, IC corrigé pour dix
groupes [−0,6924 ; 1,1202]. Les médianes des cinq plis sont
0,2190 / 0,9101 / −0,1254 / 0 / −0,2827.

La moyenne positive indique des erreurs positives importantes. Pour la MAE,
la médiane est la référence d’un décalage constant. Une moyenne positive
ne justifie donc pas une correction vers le haut.

| Groupe | n | Moyenne du résidu | Médiane |
|---|---:|---:|---:|
| Prix relatif <0,8 | 406 | 1,5318 | 0,0475 |
| Prix relatif 0,8 à <1 | 55 | 0,7444 | −0,5954 |
| Prix relatif 1 à <1,25 | 16 | 0,4262 | 0,5275 |
| Prix relatif ≥1,25 | 15 | −0,1325 | −2,3238 |
| Année ≤2005 | 132 | 1,5266 | 0,3133 |
| Année 2006–2008 | 175 | 1,9918 | 0 |
| Année 2009–2011 | 185 | 0,6357 | −0,1952 |
| Professionnels | 168 | 2,2982 | 0 |
| Particuliers | 324 | 0,8691 | 0,1305 |

Tous les intervalles corrigés des médianes de ces groupes contiennent zéro.
Les groupes de prix élevés ont peu d’observations. Les deux découpages
P73 donnent aussi des médianes proches de zéro, 0 et 0,0175, sur les
mêmes annonces.

## Information du rapport économique

La demande ne précisait pas de formule. Le rapport choisi avant calcul est
prix affiché normalisé / prix de référence hiérarchique P55, obtenu sur le
train du pli. C’est une approximation de valorisation, sans mesure
indépendante de valeur intrinsèque.

Le rapport est lié aux marges existantes sans leur être identique.
Ses corrélations de rang avec A, B et D valent respectivement 0,510,
−0,301 et 0,612. Sa corrélation avec le résidu S11 vaut −0,0235.
Après centrage des rangs dans les cellules de tertiles A × D,
la corrélation vaut **0,0408** sur 487 lignes, IC bootstrap descriptif
[−0,0399 ; 0,1248]. Par pli elle vaut −0,1609 / 0,0432 / 0,2313 /
0,1381 / 0,0030. L’intervalle conditionne sur les rangs et les cellules.

Le seuil de dépistage fixé à |0,15| avec intervalle excluant zéro n’est
pas atteint. Le rapport fournit une représentation différente, sans preuve
d’information prédictive supplémentaire exploitable ici. Cela n’exclut
pas toute relation non linéaire ou tout signal local.

## Contrôles et limites

Empreinte du train, identifiants, cinq plis 220319 et parité S11/S9 vérifiés.
Les marges A, B et D proviennent des archives P36 corrigées. Les références
de prix du diagnostic utilisent uniquement les prix du train externe.
Les résultats sont descriptifs, sur des plis déjà réutilisés. Les intervalles
groupés par vendeur conditionnent sur les prédictions archivées.

[Protocole](PROTOCOLE.md) · [Diagnostic chiffré](diagnostic.json) ·
[Code](diagnostic.py). Aucun entraînement, aucune soumission Kaggle ni
opération Git. S11 et les partitions de confirmation sont préservés.
