# Checkpoint P129–P134 — 20 décembre 2026

## Décision et références
P104 Transductive reste le meilleur modèle historique (OOF 2.62802395, dernier score public communiqué 2.67968, rang 5, leader 2.32290). Il n'y a aucune nouvelle soumission ni prédiction test dans cette campagne. P133 adaptive_regime_pool est le meilleur benchmark exploratoire vendeur-disjoint obtenu jusqu'ici, mais il ne remplace pas P104. Les deux protocoles ne sont pas comparables directement. Les plis groupés P106 contiennent 5000 annonces uniques, et les pilotes historiques deux fois le premier pli, 2000 lignes dont 1799 uniques; les plis historiques ne sont pas vendeur-disjoints.

## Résultats
Gain = MAE contrôle - MAE candidat. Intervalles bootstrap conditionnels par vendeur, descriptifs (partitions réutilisées, pas de confirmation indépendante).

| Expérience | Protocole | Candidat | Contrôle | MAE candidat | Gain |
|---|---|---|---|---:|---:|
| P129 | group 1,3 | réseau multi-tâche pool | P116 pool | 3.159803 | -0.129922 |
| P130 | group 1,3 | composition géographique pool | P116 pool | 3.025847 | +0.004034 |
| P131 | group 1–5 | contraste spatial pool | P116 pool | 2.940957 | +0.034892 |
| P133 | group 1–5 | multi-échelle adaptatif par régime pool | P131 | 2.914703 | +0.026254 |
| P133 | group 1–5 | même candidat | P116 pool | 2.914703 | +0.061146 |
| P132 | historique pilote | contraste spatial P116 seul | P116 seul | 2.905962 | +0.034677 |
| P132 | historique pilote | P104T demi-correction km connu | P104T | 2.606773 | -0.006448 |
| P134 | historique pilote | expert P99 augmenté | expert P99 | 2.715866 | +0.012402 |
| P134 | historique pilote | P99 substitution | P99 | 2.644551 | +0.004196 |
| P134 | historique pilote | P104T aval figé | P104T | 2.598461 | +0.001863 |

- P129 : réseau ordinal NumPy à sept vues, deux seeds, skip linéaire + couches tanh, snapshots et apprentissage auxiliaire masqué. Pas de gain. Contrôle CDF initial échoué; renormalisation en float64, test réussi. Log initial conservé.
- P130 : densité et composition locale cible-free sur annonces de vendeurs distincts. Gain composition faible, IC [-0.025870,0.038539], 1/2 plis négatifs.
- P131 : résidus CDF obtenus par méta-crossfit sur référence, champ spatial avec exclusion du même vendeur, shrinkage et contraste conditionnel local-ville, projection isotone. Le pilote a franchi le seuil de .03, puis extension inchangée 5/5 plis gagnés. IC gain [.026240,.044025]. Sur négociables km connu, gain local .051692.
- P132 : transfert direct du delta P131 sur P104T ne fonctionne pas. P116 seul bénéficie cependant du nouveau signal sur les deux pilotes historiques, gain .034677 IC [.009011,.059176].
- P133 : champ multi-échelle 0.004/0.008/0.015/0.025/0.05 degrés et résidu global conditionnel; coefficients non négatifs, somme <=2, shrinkage et adaptation par régime (appris uniquement sur références des plis). Le seuil pilote incrémental .03 n'a pas été franchi; extension explicitement exploratoire, modèle/protocole inchangés et coefficients réappris sur chaque référence. 5/5 plis gagnés vs P131 et P116. IC gain vs P131 [.018930,.034279]; vs P116 [.046959,.076172]. Segment négociable km connu (3160): 2.695987 vs 2.786472, gain .090485 IC [.071023,.111968]. Pas de promotion formelle.
- P134 : parité numérique du noyau expert P99 original validée (max 7.11e-15 aux deux seeds, seuil 1e-8). Injection de huit signaux résiduels multi-échelles dans le HGB ordinal. Modification aval figée P99/P104T, pas reconstruction complète de P104. Gain P104T .001863 IC [-.000058,.005312], insuffisant. Pas de promotion. Ce contrôle P99 ne rétablit PAS la parité P83/P22.

## Limites de validation
P131–P134 utilisent des résidus issus du méta-stage P116 crossfitté avec GroupKFold(3), à l'intérieur de la référence extérieure. Les features CDF P110 OOF de certains sous-ensembles de référence peuvent dépendre indirectement des labels d'autres sous-ensembles; tout le pipeline de résidus n'est donc pas entièrement imbriqué. Aucune cible du pli externe n'est utilisée pour ajuster les modèles ni les coefficients. Le vendeur n'est utilisé que pour groupe/exclusion, ni ID comme prédicteur, ni n_messages, ni données externes. Les règles doivent être vérifiées avant tout nouveau usage transductif. Les métriques OOF ne garantissent pas de gain test.

## Reproduction
Archive incrémentale, extraire à la racine d'une copie du dépôt avec les checkpoints précédents P92–P128 et caches P110/P116. Ne pas rejouer sur les seuls résultats existants, car les scripts peuvent remplacer les fichiers de cette campagne. Les protocoles de chaque essai sont inclus. Les caches sont inclus, mais ni le dépôt complet ni toutes les dépendances historiques. Aucune soumission automatique.

```powershell
python p129_work/run.py 1 3
python p130_work/run.py 1 3
python p131_work/run.py 1 3
python p131_work/run.py 2 4 5
python p132_work/run.py
python p133_work/run.py 1 3
python p133_work/run.py 2 4 5
python p134_work/run.py
python p129_work/summarize.py 129 130 131 133
```

## Prochaine expérience P135 (non exécutée)
Ne pas présenter P133 comme un nouveau champion Kaggle. Transférer l'information nouvelle de P133 en amont, en apprenant la distribution conditionnelle directement avec contexte spatial, et en construisant des résidus entièrement imbriqués du modèle fort (raw CDF puis calibration, référence seulement) avec exclusion vendeur. P134 montre pourquoi l'ajout de quelques features à un expert puis la propagation aval figée ne suffit pas. D'abord reproduire et contrôler la chaîne P104 historique ou obtenir ses prédictions internes honnêtes et CDF historiques; conserver le contrôle exact. Faire une ablation appariée sur les mêmes plis, puis extension sans ajuster la sélection à la leaderboard. Aucun résultat P135 ni garantie d'un saut vers 2.32.
