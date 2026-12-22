# P90 — Proximité honnête des arbres

P8 a déjà évalué une RandomForest/QRF avec cooccurrence en feuilles, poids de feuille et médiane pondérée : 3,55640 contre 3,07433 sur deux plis, 0/2 plis gagnés. Ce résultat précoce est moins complet que P83, mais la défaite importante et les résultats P7/P54 ne justifient pas de répéter une QRF standard.

P90 avait envisagé une variante distincte : arbres « honest » où l'échantillon de vendeurs qui apprend les partitions est séparé de celui qui fournit les distributions de cibles dans les feuilles. Le diagnostic local initial donne 4,15400 au mieux, perd de plus d'un point contre T4 dans tous les plis et ne gagne sur aucun segment. Deux pilotes de métrique supervisée ont ensuite confirmé la faiblesse des CDF locales : leur MAE vaut 4,55034 et 3,96532, sans gain sur un pli. Le contrôle de voisinage aléatoire suggère une structure, mais elle est trop bruitée pour une CDF médiane compétitive. Le critère d'arrêt préenregistré est donc maintenu avant entraînement de forêt.

**Aucun arbre de proximité honnête n'est entraîné.** C'est une décision d'allocation fondée sur les diagnostics, pas un résultat négatif empirique de cette variante. Les métriques A/B ne constituent pas un benchmark de forêt; elles renforcent uniquement la décision de ne pas poursuivre une CDF locale dans ce budget. Aucun réseau Siamese n'est lancé non plus; P63-A a déjà perdu nettement et aucune représentation classique ne montre assez de potentiel.

La configuration hypothétique (64 ExtraTrees, structure/estimation 50/50 vendeur-disjoint, feuille min 20) est conservée dans `config.json`, mais n'est pas un résultat de performance. Aucun QRF standard n'est répété.
