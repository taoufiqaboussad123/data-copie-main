# P116 — Calibration non linéaire monotone des distributions
20 décembre 2026. Protocole avant calcul p116_work/PROTOCOL.md. 
## Méthode
P110 avait fourni des CDF brutes internes seller-disjoint réellement OOF (3 par pli externe P106) et externes. P111 corrigeait les logits avec un intercept contextuel linéaire; P116 apprend une CDF conditionnelle non linéaire avec gradient boosting histogramme monotone (sklearn). Caractéristiques constantes pour annonce: design contextuel de P110; variables seuil: logit de la CDF brute et log1p(t), sur lesquelles le modèle est contraint croissant. Cibles binaires Y<=t; poids fixe d'intégration sur la grille et accent près du niveau 0.5 de la CDF brute. 180 arbres, profondeur 4, 15 feuilles, taille feuille 200 lignes seuil-augmentées, L2 15. Sans early stopping par ligne pour éviter séparation inadéquate de seuils répétés. Atomes 0/.3 évalués séparément, grille complète 449 points et médiane. CDF de sortie finies, monotones, dernier point à 1. Pas de labels externes transmis à fit. Pool avec P106 inchangé 50/50; aucun apprentissage d'un poids sans prédictions internes P106.
## Résultat
| Modèle | MAE GroupKFold (5000) |
|---|---:|
| P106 | 3.1396206571 |
| P110 pool | 3.0501494436 |
| P111 risk_interact_pool (meilleur exploratoire) | 3.0327845236 |
| P116 stand-alone | 3.015850 |
| **P116 pool** | **2.975849** |
Gain vs P106 .163772 (5.22%), IC vendeur [.125084,.203285], 5/5 plis gagnés. Gain vs P110 pool .074300, IC [.049205,.100192], 5/5. Gain vs P111 meilleur exploratoire .056936, IC [.032343,.082641], 5/5. Prouvé sur ces prédictions groupées, pas sur le leaderboard. Pilote 2205 annonces gain .069149, 2/2 et IC [.032831,.111536], seuil franchi. Extension sans modification aux 2795 autres annonces, 3/3 gains (voir P116_RESULTS.csv).
Segments vs P110: négociables 3794, gain .092903, contribution globale .070494; particuliers négociables 2359, gain .120787; professionnels négociables km absent 224, gain .197753; km absent 816, gain .118994; anciens km connu 471, gain .103412. Ces segments sont descriptifs et se recouvrent. CRPS approximatif par somme gauche P110 pool 2.162440, P116 pool 2.113460; Brier Y<=.3 0.134133→0.131895, Brier Y=0 0.110788→0.112634 (légère dégradation). 
P116 est la meilleure référence actuelle du protocole groupé. Bootstrap conditionnel aux prédictions, sur les labels réutilisés (pas une confirmation indépendante). P116 ne démontre pas un gain sur P104T car les protocoles diffèrent. P117 teste séparément le transfert historique.
