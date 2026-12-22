# P78 — Investigation des références et de l'information disponible

## Décision

S11 reste la référence, à **2,90427 sur Kaggle** et **2,99084** sur les
plis de développement. Le diagnostic ne démontre pas de gain prédictif
supplémentaire. Une différence brute entre sous-populations est observable,
et un contraste résiduel mérite d'être conservé comme observation exploratoire.
Les appariements les plus stricts ne couvrent pratiquement aucune annonce.

Ce complément P78 a été exécuté après le pilote P79, déjà archivé. Il ne
réentraîne aucun modèle et ne modifie aucune prédiction.

## 1 · Formation du prix affiché

| Archive | Ce qui a été exploré |
|---|---|
| [P47](../campagne_p47/BILAN.md) | Voisinages géographiques pondérés par prix, âge, marque et modèle. Les variantes économiques perdent 0,07378 et 0,08262 point face à S11. |
| [P76, complément](../campagne_p76/complement_economique/BILAN.md) | Diagnostic du rang technique et des offres moins chères localement. Les offres observées ne décrivent pas l'ensemble des choix réels de l'acheteur. |
| [P77](../campagne_p77/BILAN.md) | Percentiles et dispersions des prix techniques, sans géographie dans la sélection. Association faible à la difficulté, aucun gain de MAE démontré. |
| [P79](../campagne_p79/BILAN.md) | Pilote combinant références techniques, localisation et prix. Sur le pli 1, T2 obtient 3,209013 contre 3,209755 pour S11 et 3,208119 pour le témoin de prix général T1. Intervalles corrigés incluant zéro. |

P79 teste déjà une version explicite de l'interaction entre rang extérieur
et excès local d'offres moins chères. Le contrôle extérieur T3 ne permet pas
d'attribuer un bénéfice à la ville. Sur 1 000 annonces, 241 seulement sont
éligibles à T1/T2. Refaire ce pilote serait redondant. Son résultat sur un pli
ne permet pas d'exclure tout mécanisme local. Les données ne décrivent ni
les invendus, ni les dates de retrait, ni les intentions du vendeur. Elles
ne permettent pas d'identifier causalement la formation du prix.

## 2 · Hétérogénéité des anciens négociables sans km

Le segment comprend **492 annonces** (année ≤2011). Sa MAE S11 vaut
**6,35596**, contre 2,99084 globalement. Les résidus sont Y − S11.
Le détail des distributions par marque, modèle, ville, vendeur, âge, prix
absolu, prix relatif A et interactions figure dans
[sous_populations.csv](sous_populations.csv).

| Type de vendeur | n | Médiane de remise | Part de zéros | MAE S11 | Médiane du résidu |
|---|---:|---:|---:|---:|---:|
| Professionnels | 168 | 4,65 | 42,86 % | 7,10 | 0,00 |
| Particuliers | 324 | 12,25 | 6,48 % | 5,97 | 0,13 |

La différence brute de médiane entre types garde le même signe sur les
cinq plis, mais le contraste des médianes des résidus change de signe.
La distinction vendeur est déjà utilisée par S11. Pour 2009–2011 et A>0,15
(49 annonces), la médiane du résidu vaut −2,32. Le contraste de médianes
avec le reste du segment est négatif sur cinq plis, de −3,91 à −0,28.
C'est une observation exploratoire après de nombreux découpages, sans
correction de multiplicité. Les groupes diffèrent aussi par marque, prix,
ville et vendeur. P36 et P75 ont déjà étudié des interactions voisines.
Ce contraste ne démontre ni une correction stable hors échantillon ni un
gain de MAE. Les autres contrastes et leurs effectifs sont conservés dans
[contrastes_plis.csv](contrastes_plis.csv).

## 3 · Information disponible et annonces similaires

Les niveaux de similarité sont emboîtés et définis sans remise ni résidu.
Le tableau porte sur des paires de vendeurs distincts. Pour les différences
de résidus, les deux annonces doivent appartenir au **même pli externe**.
Les moyennes de différences absolues sont équilibrées par annonce selon
son nombre de liens, afin de limiter la surreprésentation des grands groupes.

| Niveau | Paires tous plis | Paires même pli | Paires négociables même pli | Écart moyen de remise | Écart moyen de résidu |
|---|---:|---:|---:|---:|---:|
| L0 · technique large | 16 724 | 3 361 | 1 980 | 6,127 | 4,384 |
| L1 · technique resserrée | 3 938 | 820 | 447 | 5,391 | 3,582 |
| L2 · version, ville, prix | 3 | 0 | 0 | — | — |
| L3 · proximité très stricte | 0 | 0 | 0 | — | — |

Les deux dernières colonnes concernent uniquement les paires **toutes deux
négociables du même pli**. L0 impose marque, modèle, carburant, boîte et
année à ±2 ans. L1 ajoute carrosserie, année à ±1, cylindrée à 20 % près et
kilométrages compatibles. L2 ajoute version renseignée, année exacte, ville
et prix à 15 % près. L3 resserre prix, distance, cylindrée, km et équipements.
La liste exacte figure dans [PROTOCOLE](PROTOCOLE.md).

Dans le segment prioritaire, L0 donne 315 paires tous plis, dont 72 du même
pli, avec écarts moyens 10,115 de remise et 7,663 de résidu. L1 donne
123 paires tous plis, dont 27 du même pli, avec écarts 9,301 et 6,810.
L2 et L3 ne fournissent aucune paire de ce segment. Les moyennes de L0 et
L1 portent sur des compositions différentes. L'intervalle par composantes
de vendeurs n'est pas fourni pour L1 ciblé, car la plus grande composante
dépasse 25 % des paires.

Pour chaque paire, ΔY = ΔS11 + Δrésidu. Les carrés comportent aussi
2 × ΔS11 × Δrésidu. Sur les paires L1 ciblées du même pli, les moyennes
pondérées sont respectivement 126,226, 38,199, 77,911 et 10,116.
Ces termes décrivent la prédiction observée, son erreur et leur interaction.
Ils ne séparent pas l'erreur réductible du bruit intrinsèque. Les variables
non observées, les erreurs de mesure et la forme du modèle peuvent tous
contribuer aux résidus. Les liens se recouvrent et les petits effectifs
augmentent l'incertitude. Aucun plancher théorique de MAE n'est établi.

### Comparaison historique

[P18](../campagne_p18/BILAN.md) apprenait les différences entre paires et
échouait face à P12. [P57](../campagne_p57/BILAN.md) détectait un signal de
signe, partiellement lié aux masses, sans démontrer une correction de MAE.
[P61](../campagne_p61/BILAN.md) cherchait des identités physiques et trouvait
zéro lien strict selon ses critères. P78 mesure une progression de
similarité et sa couverture, sans identifier physiquement les véhicules.
Les définitions diffèrent de P61. Une ressemblance ne prouve pas l'identité.

## Limites et décision

Les observations montrent à la fois une structure déjà captée par S11 et
une variation résiduelle importante. Elles ne déterminent pas quelle part
de cette variation est prévisible avec les variables disponibles. Aucun
nouveau modèle n'est sélectionné. Une éventuelle expérience demanderait
une hypothèse fixée à l'avance, une validation imbriquée et des comparaisons
appariées par vendeur. Les plis historiques ont déjà servi à de nombreuses
analyses et ne constituent pas une confirmation indépendante.

## Reproduction

[Script](diagnostic.py) · [Résultats](results.json) ·
[Sous-populations](sous_populations.csv) · [Contrastes](contrastes_plis.csv).

Depuis la racine, exécuter `.venv-windows\\Scripts\\python.exe -B -X utf8 research/campagne_p78/diagnostic.py`.
Le script vérifie le SHA-256 du train et l'alignement des OOF. Il utilise
uniquement le train officiel, sans messages, test ou partitions de confirmation.
Les sorties P78 sont réécrites par cette commande. Aucune opération Git
ou soumission n'a été réalisée.
