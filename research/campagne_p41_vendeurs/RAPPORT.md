# P41 · Le vendeur explique-t-il encore les erreurs de S9 ?

**Verdict.** S9 exploite déjà le type de vendeur, les attributs d'annonce et une partie de l'identité. Les archives ne montrent pas de biais stable et important qui se corrigerait par une constante pour chaque professionnel. Un signal plus étroit subsiste pour la fréquence des petites remises, surtout dans certains groupes de vendeurs de taille intermédiaire. Il justifie au plus un test ciblé. **Ni ce signal ni le moyennage de graines ne fournissent un chemin crédible démontré vers 2,50.**

[Audit du code avec lignes et historique](CODE_ET_HISTORIQUE.md) · [Protocole proposé](PLAN.md) · [Indicateurs par vendeur et pli](vendeurs_oof.csv) · [Résultats détaillés](diagnostic.json) · [Script](audit.py).

## 1. Vendeur connu et vendeur effectivement représenté

Parmi les 1 176 annonces professionnelles du test, 1 175 ont un identifiant déjà présent dans le train. Aucun des 1 824 particuliers ne revient. Pour une annonce professionnelle test, le nombre médian de références du même vendeur est 24, tous statuts réunis. Il descend à 17 pour les négociables comparées aux seules négociables et à 7 pour les fermes comparées aux seules fermes.

| Références pertinentes par professionnel | ≥ 1 | ≥ 5 | ≥ 10 | ≥ 25 |
|---|---:|---:|---:|---:|
| Test, tout statut, 1 176 lignes | 1 175 | 1 134 | 868 | 583 |
| Test, négociables, 833 lignes | 832 | 724 | 550 | 320 |
| Test, fermes, 343 lignes | 316 | 209 | 134 | 78 |
| OOF, négociables, 1 435 lignes | 1 418 | 1 145 | 848 | 492 |
| OOF, fermes, 608 lignes | 574 | 350 | 232 | 125 |

**Deux seuils différents dans S8.** L'encodeur du HGB principal voit aussi les fermes et crée une modalité propre à partir de dix occurrences. Parmi les négociables professionnelles hors pli, 989 sur 1 435 passent ce seuil. Le HGB apprend sur les négociables avec 25 observations minimum par feuille. Seules 492 ont 25 références négociables du même vendeur. Pour les 497 autres qui ont une indicatrice propre mais moins de 25 exemples négociables, la colonne ne peut pas isoler ce vendeur à elle seule. Au test, les effectifs correspondants sont 618 et 320 sur 833. Les chemins indirects et le regroupement catégoriel de P22 restent possibles. Ces chiffres mesurent la capacité de représentation, pas l'importance réelle dans les arbres.

**Prudence sur la signification de l'identifiant.** Sur 129 professionnels train, 128 changent de ville, 129 changent de volume annoncé et d'ancienneté, 115 changent de statut de vérification. Parmi les 377 couples identifiant–mois ayant plusieurs annonces, 374 présentent plusieurs anciennetés. Le test donne 218 sur 218. Le mois ne précise pas l'année. Ces incohérences apparentes ne prouvent pas une erreur ou une anonymisation. Elles fragilisent l'interprétation d'un identifiant comme une politique commerciale uniforme. Le dictionnaire exhaustif n'est pas disponible localement.

## 2. Ce que les comportements passés prédisent hors pli

**Méthode.** Seuls les CSV officiels et les archives dérivées du projet sont utilisés. Le script exclut les messages dès la lecture et vérifie l'empreinte du train, l'ordre des identifiants, les indices des cinq plis 220319 et la formule S9 = 0,75 S8 + 0,25 P22 partagé. Pour chaque bloc, l'historique d'un vendeur provient des quatre autres blocs, séparément par statut. Jamais de résidu global d'un autre pli comme entrée. Les statistiques du bloc tenu à part servent uniquement à l'évaluation. Les moyennes d'ensemble ci-dessous décrivent les réponses observées des lignes évaluées. Aucun entraînement.

Zéro signifie Y = 0, minimale Y = 0,3, quasi nulle au sens large Y ≤ 0,3 et importante Y ≥ 15. Le train n'a aucune remise entre 0 et 0,3. Le fichier [vendeurs_oof.csv](vendeurs_oof.csv) donne une ligne par vendeur présent dans un bloc d'évaluation, statut et découpage temporel. Les colonnes hist_ sont les seules références hors pli. Les colonnes sans préfixe sont les observations de validation, discount indique la médiane et n l'effectif. Une cellule historique vide indique l'absence de référence. Les proportions sont entre 0 et 1.

| Professionnels | n | Zéro | Exactement 0,3 | ≤ 0,3 | Médiane | ≥ 15 |
|---|---:|---:|---:|---:|---:|---:|
| Tous | 2 043 | 57,81 % | 8,81 % | 66,62 % | 0 | 6,75 % |
| Négociables | 1 435 | 41,95 % | 12,47 % | 54,43 % | 0,3 | 8,92 % |
| Fermes | 608 | 95,23 % | 0,16 % | 95,39 % | 0 | 1,64 % |

Un vendeur publiant davantage de prix fermes affichera mécaniquement un taux de zéro élevé. Les analyses principales portent donc sur les négociables professionnelles.

### Dispersion et reproductibilité

Avec au moins dix références négociables antérieures au sens du découpage, on dispose de 140 couples vendeur–pli correspondant à 34 identifiants et 848 annonces de validation. Chaque couple a le même poids dans ce tableau. La corrélation de Pearson compare la statistique des quatre autres plis à celle des lignes du vendeur tenues à part.

| Mesure | 10e percentile historique | Médiane historique | 90e percentile historique | Corrélation à partir de 10 références | Dès 5 références |
|---|---:|---:|---:|---:|---:|
| Taux de zéro | 23,0 % | 41,7 % | 54,5 % | +0,106 | +0,087 |
| Taux à 0,3 | 0 % | 10,3 % | 20,0 % | +0,080 | +0,241 |
| Taux ≤ 0,3 | 33,2 % | 51,8 % | 66,7 % | +0,237 | +0,076 |
| Médiane de remise | 0 | 0,3 | 4,605 | +0,256 | +0,153 |
| Taux ≥ 15 | 0 % | 9,0 % | 15,4 % | −0,166 | −0,047 |

Les vendeurs diffèrent en apparence, mais la dispersion excède ce qui se reproduit de manière fiable. Exemple de bruit d'échantillonnage, une proportion proche de 50 % sur dix observations indépendantes a une erreur type d'environ 16 points de pourcentage. Les petits groupes de validation ajoutent du bruit. Les couples vendeur–pli ne sont pas indépendants. Les historiques se recouvrent, les mêmes vendeurs reviennent. Chez les fermes avec au moins dix références, la corrélation du taux de zéro est −0,069 sur dix vendeurs. Une médiane presque toujours nulle est peu discriminante.

### Stabilité selon le mois

On restreint les historiques aux mois 1–4 des quatre autres plis, et les observations évaluées aux mois 5–9 du pli tenu à part. Avec au moins cinq références, 447 annonces négociables de 20 professionnels subsistent. Les corrélations entre fractions historiques et ultérieures sont +0,152 pour le zéro, −0,036 pour la minimale, +0,222 pour les quasi nulles et +0,312 pour les importantes. La médiane donne +0,048. À dix références, il ne reste que six vendeurs et 289 annonces. La corrélation des remises importantes devient −0,306 et celle des médianes +0,011.

Cette comparaison porte sur l'ordre des mois disponibles. Elle ne garantit ni l'année de publication ni la disponibilité du résultat de la vente à la date de l'annonce suivante. Les modèles S9 archivés ont été ajustés par plis aléatoires. Il ne s'agit donc pas d'une validation prospective de S9. Les fortes remises ne montrent pas de stabilité temporelle robuste.

### Le taux du vendeur peut-il remplacer la probabilité P22 ?

Le score de Brier est la moyenne de (indicatrice de petite remise − probabilité)². Plus il est faible, plus la probabilité est précise. Comparaison sur les 1 418 négociables professionnelles avec au moins une référence. Le taux global est celui des négociables professionnelles des quatre autres plis. Le taux individuel est la fréquence descriptive du même événement dans l'historique du vendeur. P22 fournit déjà L = p₀ + (1−p₀)pₘ hors pli.

| Historique négociable | n | Fréquence vendeur | Fréquence globale | P22 |
|---|---:|---:|---:|---:|
| 1 à 4 | 273 | 0,340 | 0,250 | 0,196 |
| 5 à 9 | 297 | 0,295 | 0,249 | 0,176 |
| 10 à 24 | 356 | 0,246 | 0,249 | 0,184 |
| 25 et plus | 492 | 0,247 | 0,247 | 0,194 |
| Ensemble couvert | 1 418 | **0,275** | **0,249** | **0,188** |

Le taux individuel brut est insuffisant dans chaque tranche face à P22. Ce résultat ne mesure pas la contribution supplémentaire d'un taux conditionnel régularisé. P22 contient déjà le vendeur et de nombreux attributs du véhicule.

## 3. Effet individuel ou composition des annonces ?

### Premier contrôle, comparer des lignes proches

L'historique de petites remises H est calculé sans le pli de la ligne. Dans le pli évalué, on compare H avec la petite remise observée, avec son écart à la probabilité P22 et avec le signe de Y − S9. Une corrélation négative avec ce dernier signifie que les vendeurs à fort H tendent à recevoir des prédictions trop hautes. On soustrait les moyennes de cellule de chaque variable pour calculer des corrélations descriptives intra-cellule, sans produire de correction ni d'entrée pour un modèle. Les cellules sans deux vendeurs distincts sont écartées.

Les cellules larges croisent pli, année ≤ 2011, absence de km, tranche du prix normalisé (50 000 et 150 000 MAD) et cylindrée normalisée ≤ 1,8 L. Les cellules fines remplacent la cylindrée par la marque et le modèle exacts. Les prix fermes sont séparés. Les classes d'âge et de prix restent grossières. Les versions, l'état réel et les acheteurs ne sont pas rendus identiques.

| Historiques | Contrôle | Annonces | Vendeurs | Corr. H avec Y ≤ 0,3 | Avec écart à P22 | Avec signe du résidu S9 |
|---|---|---:|---:|---:|---:|---:|
| ≥ 5 | Large | 1 131 | 71 | +0,064 | +0,003 | −0,053 |
| ≥ 5 | Fin | 335 | 60 | +0,058 | +0,021 | −0,089 |
| ≥ 10 | Large | 839 | 34 | +0,135 | +0,052 | −0,106 |
| ≥ 10 | Fin | 204 | 27 | +0,304 | +0,209 | −0,342 |

Sur les 204 lignes, le signe est négatif dans chaque pli, de −0,554 à −0,209. En retirant chaque vendeur à tour de rôle et en recentrant, la corrélation varie de −0,420 à −0,269. Mais **95 cellules se partagent ces 204 lignes**, les comparaisons sont très locales et le changement de seuil modifie aussi les cellules admissibles. Les 204 annonces ne représentent que 0,10547 point de perte globale, même en supprimant toute leur erreur.

Avec le contrôle large, la relation au signe vaut +0,030 pour 5–9 références, −0,181 pour 10–24 et −0,035 pour 25 ou plus. Dans le groupe intermédiaire, elle reste entre −0,211 et −0,157 au retrait d'un vendeur. Pour 25 ou plus, il reste seulement huit professionnels. Aucun seuil n'a été confirmé indépendamment. Sélectionner les 10–24 après cette inspection surévaluerait la solidité du résultat. À dix références dans le contrôle large, la corrélation de la médiane historique avec le résidu numérique n'est que +0,019. La fréquence historique des fortes remises est liée à l'indicatrice de forte remise à −0,030.

### Second contrôle, erreurs partagées par deux annonces du même vendeur

Les prédictions de deux plis différents peuvent avoir appris l'une sur la cible de l'autre. On forme donc les paires **dans un même pli de validation**. Le modèle n'a vu aucune des deux réponses. On calcule la corrélation en donnant le même poids aux deux orientations d'une paire. Pour situer l'observation, 999 permutations des vecteurs de résultats sont faites séparément dans chaque cellule du même pli et du même statut. Le premier contrôle reprend les cellules larges et la période 1–4 ou 5–9. Le second garde période, ancienneté et disponibilité des km mais regroupe par tranche de prédiction S9 plutôt que prix et cylindrée. Ces permutations ne sont pas des intervalles de confiance d'un modèle réentraîné.

| Paires négociables | Corr. résidus S9 | Corr. signes S9 | Corr. erreurs sur L |
|---|---:|---:|---:|
| 6 021 paires, 106 vendeurs | +0,0048 | +0,0011 | +0,0014 |
| 2 563 paires entre périodes différentes | +0,0236 | −0,0050 | +0,0032 |
| 3 158 paires sans le premier vendeur | +0,0002 | −0,0002 | −0,0089 |

Pour l'ensemble, les plages centrales à 95 % des permutations contrôlées par véhicule sont environ [−0,025 ; +0,019] pour le résidu et [−0,024 ; +0,022] pour son signe. Les valeurs observées y sont incluses. Les erreurs de probabilité de zéro donnent +0,0205, puis −0,0124 sans le vendeur dominant. Les 1 199 paires de prix fermes donnent −0,0103 pour les résidus. Les paires se recouvrent. Un professionnel porte à lui seul 2 863 des 6 021 paires négociables.

**Interprétation.** Le premier contrôle cherche une association d'un historique brut avec une erreur future hors pli. Le deuxième cherche une ressemblance entre erreurs contemporaines et surpondère les gros vendeurs. Le signal local du premier ne se généralise pas à un décalage commun de toutes les annonces. Aucun effet causal de l'identité n'est établi. L'effet déjà capté par S9 n'est pas identifiable sans une ablation entraînée sans vendeur.

## 4. Quel gain reste mathématiquement possible ?

| Population | n | MAE S9 | Part de l'erreur | Contribution globale |
|---|---:|---:|---:|---:|
| Professionnels négociables | 1 435 | 3,29786 | 30,53 % | 0,94649 |
| Professionnels fermes | 608 | 0,64759 | 2,54 % | 0,07875 |
| Tous professionnels | 2 043 | 2,50913 | **33,07 %** | **1,02523** |
| Particuliers | 2 957 | 3,50809 | 66,93 % | 2,07469 |

Passer de 3,01505 à 2,50 sur Kaggle demanderait 0,51505 point. La part des professionnels dans les lignes publiques évaluées est inconnue. Sur les OOF, passer de 3,09992 à 2,50 exigerait 0,59992 global, donc 1,46823 de gain moyen chez tous les professionnels, soit près de 59 % de leur erreur, ou 2,09031 chez les seuls professionnels négociables. Leur MAE devrait tomber à 1,20755 si eux seuls progressaient. Les deux objectifs ne sont pas interchangeables.

**Oracle rétrospectif sur les sorties OOF figées.** Supposons que l'on connaisse les réponses et puisse choisir un unique décalage idéal par groupe sur les 5 000 lignes. Sans écrêtage, la perte minimale est la somme des résidus de la moitié haute moins celle de la moitié basse, en ignorant la médiane centrale. Avec écrêtage dans [0,100], la perte est affine par morceaux. Les ruptures sont −prédiction, Y−prédiction et 100−prédiction. Le script évalue uniquement la borne de perte. Aucun décalage n'est retenu, transféré ou évalué comme modèle.

| Liberté de l'oracle chez les professionnels | Gain global maximal sans écrêtage | Avec écrêtage |
|---|---:|---:|
| Une constante par vendeur | 0,00829 | 0,07732 |
| Une constante par vendeur sur négociables seulement | 0,03142 | 0,09390 |
| Une constante par vendeur et statut | 0,03651 | 0,09929 |

L'écrêtage change la borne parce que les prédictions proches de zéro peuvent rester à zéro malgré un grand décalage négatif. Même le dernier oracle ne descend qu'à 3,00063 sur ces OOF. Il connaît les vraies réponses, notamment celles de groupes minuscules. **Ce plafond ne concerne que les translations fixes du tableau OOF.** Il ne borne ni des ajustements différents par pli, ni un changement de probabilité dépendant du véhicule, ni le test. Aucune performance réalisable de partage partiel n'a été mesurée ici.

## 5. Moyennage de graines

[P20-B](../campagne_p20/BILAN_P20_B.md) a changé seulement les partitions internes du correcteur de P12, voir [correctors, L37–58](../campagne_p20/run_p20b.py#L37). Trois corrections moyennées donnent 3,19277 contre 3,19155, perte de 0,00122. [P20-D](../campagne_p20/BILAN_P20_D.md) a décalé toutes les partitions internes de S5, y compris les références de prix. Ce ne sont pas deux simples graines d'arbre.

Le script vérifie le découpage commun 170319 des archives P20-D et [P21](../campagne_p21/BILAN_P21_A_PHASE1.md). Pour isoler la diversification, on garde la même branche A/B et on compare deux choix du second demi-poids. Ce sont des contrastes descriptifs sur sorties figées, sans recherche de poids. Aucune moyenne entre découpages externes différents.

| Construction | Historique seul | Diversifié seul | Moyenne des deux | Gain de la moyenne sur la moyenne des pertes |
|---|---:|---:|---:|---:|
| S5 | 3,20325 | 3,19244 | 3,17432 | 0,02352 |
| 50 % A/B et 50 % S5 | 3,16811 | 3,15259 | 3,15345 | 0,00690 |

Pour S5, la moyenne gagne 0,02893 sur l'historique, dont une partie tient à la meilleure seconde réalisation. Dans la construction S8, elle gagne 0,01467 sur la variante historique mais perd 0,00086 face à la variante diversifiée seule. Les corrélations résiduelles sur négociables sont de 0,9676 puis 0,9917. Le bénéfice de diversification déjà capté par S8 est limité. Une troisième graine indépendante de la chaîne entière n'est pas archivée sur ces mêmes plis. La différence de MAE entre partitions externes ne donne pas le gain attendu d'une graine ajoutée. Aucune extrapolation numérique à S9 ou au score public ne serait fondée.

## 6. Décision et reproductibilité

La seule hypothèse encore défendable ici est un ajustement très régularisé de la probabilité de remise ≤ 0,3 sur les professionnels négociables, après contrôle de la composition par P22. Son intérêt potentiel paraît modeste. Une correction uniforme par vendeur et une campagne de graines supplémentaires ne sont pas prioritaires. [Plan expérimental conditionné à autorisation](PLAN.md).

Depuis la racine du dépôt, la commande suivante reproduit uniquement les statistiques, le CSV et le JSON dans ce dossier.

~~~powershell
.\.venv-windows\Scripts\python.exe -B research/campagne_p41_vendeurs/audit.py
~~~

Les empreintes des sources sont dans le JSON. Les champs neg, fermes, tous séparent les statuts, normal désigne les quatre autres plis et avant la comparaison entre périodes. Les intervalles de permutation suivent l'ordre des variables donné par ordre_paires. Les seuils et segmentations sont exploratoires. Aucun accès aux réserves 8173 et 9029, aucune modification des modèles historiques, aucune opération Git ni soumission.
