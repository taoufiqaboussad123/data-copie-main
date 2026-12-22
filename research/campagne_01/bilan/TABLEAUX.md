# P0–P2 · Tableaux de validation

MAE en points de remise. Un gain positif correspond à une baisse de MAE par rapport à la référence stricte du même protocole. Durées en secondes sur cette machine pour les cinq plis, avec réutilisation de calculs et concurrence entre processus. Les intervalles à 95 % sont conditionnels aux prédictions obtenues. Ils ne corrigent pas la sélection multiple.

Les tableaux détaillés au format CSV donnent les valeurs à dix décimales. Le pli 0 agrège les cinq plis en pondérant chaque ligne également. Les segments se recoupent.

## Hybride

### MAE et temps de calcul

| Recette | P1 | P2 | P3 | P4 | P5 | MAE | Gain | IC bas | IC haut | s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Marché brut | 3,47559 | 3,58578 | 3,39286 | 3,24052 | 3,05080 | 3,34911 | -0,03132 | -0,05195 | -0,01010 | 80 |
| Correction historique | 3,41287 | 3,54495 | 3,37235 | 3,22022 | 3,01792 | 3,31366 | 0,00413 | -0,01018 | 0,01760 | 165 |
| Référence stricte | 3,41814 | 3,56232 | 3,39164 | 3,22883 | 2,98802 | 3,31779 | 0,00000 | 0,00000 | 0,00000 | 247 |
| Prix normalisé | 3,40095 | 3,55646 | 3,35768 | 3,21080 | 2,94175 | 3,29353 | 0,02426 | -0,00613 | 0,05775 | 156 |
| Cylindrée normalisée | 3,40004 | 3,55367 | 3,27543 | 3,21542 | 2,91161 | 3,27123 | 0,04656 | 0,01523 | 0,07771 | 284 |
| Deux unités | 3,35665 | 3,55597 | 3,31166 | 3,20823 | 2,88372 | 3,26325 | 0,05454 | 0,01727 | 0,09153 | 242 |
| Net direct | 11,19434 | 10,00136 | 10,48691 | 10,31524 | 10,13148 | 10,42587 | -7,10808 | -7,47287 | -6,75339 | 43 |
| Net sans correction | 3,43836 | 3,57045 | 3,31799 | 3,23345 | 3,02512 | 3,31707 | 0,00071 | -0,03580 | 0,03852 | 149 |
| Net avec correction | 3,38154 | 3,51589 | 3,30203 | 3,22861 | 2,98341 | 3,28230 | 0,03549 | 0,00091 | 0,07120 | 375 |
| Médiane par seuils | 3,50860 | 3,65487 | 3,39261 | 3,22640 | 3,02633 | 3,36176 | -0,04397 | -0,08742 | -0,00174 | 165 |
| Exceptions fermes | 3,41814 | 3,56262 | 3,39164 | 3,22883 | 2,98802 | 3,31785 | -0,00006 | -0,00019 | 0,00000 | 248 |
| Deux unités + affiché physique | 3,31916 | 3,53433 | 3,25544 | 3,20320 | 2,94787 | 3,25200 | 0,06579 | 0,02803 | 0,10178 | 231 |
| Deux unités + net physique | 3,32694 | 3,47966 | 3,27133 | 3,21219 | 2,94810 | 3,24764 | 0,07014 | 0,03421 | 0,10827 | 211 |
| Décote Ridge affiché | 3,33147 | 3,44301 | 3,27416 | 3,17861 | 2,92100 | 3,22965 | 0,08814 | 0,04457 | 0,13772 | 84 |
| Décote Ridge net | 3,29182 | 3,31033 | 3,23972 | 3,16417 | 2,87179 | 3,17557 | 0,14222 | 0,09399 | 0,19418 | 84 |

### MAE par segment

Les colonnes par type de vendeur, ancienneté et kilométrage concernent les prix négociables. Les deux dernières colonnes portent sur tous les prix.

| Recette | Ferme | Négociable | Pro | Particulier | ≤ 2011 | Km absents | Km connus | Prix atypique | Cyl. atypique |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Marché brut | 2,0102 | 3,7747 | 3,6470 | 3,8524 | 5,3800 | 6,4166 | 3,2447 | 4,5246 | 3,2165 |
| Correction historique | 2,0102 | 3,7280 | 3,5670 | 3,8259 | 5,3080 | 6,3491 | 3,2021 | 4,6007 | 3,1404 |
| Référence stricte | 2,0102 | 3,7334 | 3,5642 | 3,8364 | 5,2962 | 6,3539 | 3,2077 | 4,7642 | 3,1235 |
| Prix normalisé | 2,0102 | 3,7015 | 3,5384 | 3,8006 | 5,2870 | 6,3233 | 3,1754 | 4,2920 | 3,1504 |
| Cylindrée normalisée | 2,0102 | 3,6721 | 3,5016 | 3,7758 | 5,1922 | 6,2698 | 3,1509 | 4,6834 | 3,1840 |
| Deux unités | 2,0102 | 3,6616 | 3,5081 | 3,7549 | 5,2257 | 6,3225 | 3,1277 | 4,2380 | 3,1591 |
| Net direct | 2,0102 | 13,1010 | 13,3144 | 12,9711 | 13,1969 | 15,6451 | 12,5905 | 10,5434 | 10,3181 |
| Net sans correction | 2,0102 | 3,7325 | 3,5940 | 3,8167 | 5,2729 | 6,4245 | 3,1924 | 4,2264 | 3,0490 |
| Net avec correction | 2,0102 | 3,6867 | 3,5109 | 3,7936 | 5,2045 | 6,3962 | 3,1430 | 4,2706 | 2,9753 |
| Médiane par seuils | 2,0102 | 3,7914 | 3,5718 | 3,9250 | 5,3752 | 6,4532 | 3,2573 | 5,1747 | 3,2771 |
| Exceptions fermes | 2,0104 | 3,7334 | 3,5642 | 3,8364 | 5,2962 | 6,3539 | 3,2077 | 4,7642 | 3,1235 |
| Deux unités + affiché physique | 2,0102 | 3,6467 | 3,4717 | 3,7532 | 5,1948 | 6,3247 | 3,1094 | 4,0666 | 3,0263 |
| Deux unités + net physique | 2,0102 | 3,6410 | 3,4783 | 3,7399 | 5,1830 | 6,3400 | 3,0995 | 4,2609 | 3,0518 |
| Décote Ridge affiché | 2,0102 | 3,6173 | 3,4101 | 3,7433 | 5,1636 | 6,2806 | 3,0829 | 4,3639 | 2,9654 |
| Décote Ridge net | 2,0102 | 3,5460 | 3,3952 | 3,6377 | 5,0681 | 6,2800 | 2,9975 | 4,5047 | 3,0055 |

### Estimation auxiliaire

Erreur absolue moyenne sur log(1 + prix), en MAD et en pourcentage du prix affiché normalisé. Les cibles nettes et affichées diffèrent.

| Recette | Cible | Log | MAD | % du prix |
|---|---:|---:|---:|---:|
| brut | affiche_normalise | 0,1940 | 28193,1946 | 19,8875 |
| Prix normalisé | affiche_normalise | 0,1940 | 28183,8757 | 19,9503 |
| Cylindrée normalisée | affiche_normalise | 0,1904 | 27551,8651 | 19,4912 |
| Deux unités | affiche_normalise | 0,1903 | 27498,6089 | 19,5386 |
| Net avec correction | net | 0,2311 | 42166,2800 | 19,7000 |
| Deux unités + affiché physique | affiche_normalise | 0,2398 | 45000,1718 | 21,6692 |
| Deux unités + net physique | net | 0,2311 | 42166,2800 | 19,7000 |
| Décote Ridge affiché | affiche_normalise | 0,1660 | 22918,9382 | 16,9951 |
| Décote Ridge net | net | 0,1569 | 20827,7930 | 15,0489 |

### Différences appariées entre variantes

| Témoin | Candidat | Gain | IC bas | IC haut | Plis gagnés |
|---|---:|---:|---:|---:|---:|
| Deux unités + affiché physique | Deux unités + net physique | 0,00436 | -0,02498 | 0,03391 | 1 |
| Deux unités | Deux unités + net physique | 0,01560 | -0,01582 | 0,04614 | 3 |
| Deux unités | Deux unités + affiché physique | 0,01125 | -0,01889 | 0,04186 | 4 |
| Décote Ridge affiché | Décote Ridge net | 0,05408 | 0,02379 | 0,08594 | 5 |
| Deux unités | Décote Ridge affiché | 0,03360 | -0,00477 | 0,07566 | 4 |
| Deux unités | Décote Ridge net | 0,08768 | 0,04255 | 0,13499 | 5 |
| Marché brut | Net sans correction | 0,03204 | 0,00130 | 0,06318 | 5 |
| Cylindrée normalisée | Deux unités | 0,00798 | -0,02643 | 0,04288 | 3 |
| Prix normalisé | Deux unités | 0,03028 | -0,00031 | 0,05884 | 5 |

### Probabilités et calibration

| Segment | Événement | Observé | Prédit | Brier | Maximum | Préd. > 50 % | Vrais positifs |
|---|---:|---:|---:|---:|---:|---:|---:|
| negociable | zero | 0,2035 | 0,1986 | 0,1173 | 0,8765 | 481 | 309 |
| negociable | jusqua_03 | 0,3437 | 0,3323 | 0,1631 | 0,9424 | 999 | 702 |
| negociable | exact_03 | 0,1402 | 0,1337 | 0,1073 | 0,7223 | 53 | 32 |
| ferme | positif | 0,1584 | 0,1575 | 0,1203 | 0,5106 | 1 | 0 |

## KFold 42

### MAE et temps de calcul

| Recette | P1 | P2 | P3 | P4 | P5 | MAE | Gain | IC bas | IC haut | s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Marché brut | 3,05500 | 3,32705 | 3,43570 | 3,45834 | 3,32173 | 3,31956 | -0,03328 | -0,05073 | -0,01556 | 57 |
| Correction historique | 3,03388 | 3,26811 | 3,39033 | 3,41022 | 3,31570 | 3,28365 | 0,00263 | -0,00831 | 0,01413 | 144 |
| Référence stricte | 3,02086 | 3,29088 | 3,37706 | 3,40688 | 3,33574 | 3,28628 | 0,00000 | 0,00000 | 0,00000 | 169 |
| Prix normalisé | 3,02503 | 3,24918 | 3,36767 | 3,34570 | 3,35054 | 3,26762 | 0,01866 | -0,01554 | 0,05222 | 215 |
| Cylindrée normalisée | 3,00257 | 3,24837 | 3,35395 | 3,36726 | 3,30912 | 3,25625 | 0,03003 | -0,00443 | 0,06327 | 267 |
| Deux unités | 2,99943 | 3,23901 | 3,35540 | 3,37143 | 3,27919 | 3,24889 | 0,03739 | 0,00285 | 0,07242 | 209 |
| Net direct | 10,31908 | 10,93212 | 10,14839 | 10,08155 | 9,95215 | 10,28666 | -7,00037 | -7,35947 | -6,63705 | 41 |
| Net sans correction | 2,95859 | 3,27565 | 3,38253 | 3,44406 | 3,27107 | 3,26638 | 0,01991 | -0,01973 | 0,05924 | 121 |
| Net avec correction | 2,94087 | 3,20801 | 3,31326 | 3,40680 | 3,29698 | 3,23319 | 0,05310 | 0,01617 | 0,09026 | 305 |
| Médiane par seuils | 3,01051 | 3,31300 | 3,41753 | 3,49294 | 3,39289 | 3,32537 | -0,03909 | -0,08656 | 0,00318 | 143 |
| Exceptions fermes | 3,02086 | 3,29088 | 3,37706 | 3,40688 | 3,33574 | 3,28628 | 0,00000 | 0,00000 | 0,00000 | 170 |
| Deux unités + affiché physique | 2,99084 | 3,22463 | 3,32059 | 3,32918 | 3,32682 | 3,23841 | 0,04787 | 0,01140 | 0,08469 | 127 |
| Deux unités + net physique | 2,96380 | 3,20478 | 3,31035 | 3,35463 | 3,27692 | 3,22210 | 0,06419 | 0,02475 | 0,10509 | 123 |
| Décote Ridge affiché | 2,92605 | 3,26042 | 3,26850 | 3,33990 | 3,29363 | 3,21770 | 0,06858 | 0,02500 | 0,11487 | 86 |
| Décote Ridge net | 2,95179 | 3,20375 | 3,15205 | 3,25982 | 3,28689 | 3,17086 | 0,11542 | 0,07070 | 0,16530 | 85 |

### MAE par segment

Les colonnes par type de vendeur, ancienneté et kilométrage concernent les prix négociables. Les deux dernières colonnes portent sur tous les prix.

| Recette | Ferme | Négociable | Pro | Particulier | ≤ 2011 | Km absents | Km connus | Prix atypique | Cyl. atypique |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Marché brut | 2,0102 | 3,7358 | 3,6312 | 3,7994 | 5,2921 | 6,3057 | 3,2202 | 4,1708 | 3,1751 |
| Correction historique | 2,0102 | 3,6884 | 3,5653 | 3,7633 | 5,2293 | 6,2683 | 3,1708 | 4,1706 | 3,0815 |
| Référence stricte | 2,0102 | 3,6919 | 3,5726 | 3,7645 | 5,2347 | 6,2691 | 3,1748 | 4,1685 | 3,1137 |
| Prix normalisé | 2,0102 | 3,6673 | 3,5241 | 3,7545 | 5,2452 | 6,2957 | 3,1400 | 4,6447 | 3,0987 |
| Cylindrée normalisée | 2,0102 | 3,6523 | 3,4711 | 3,7626 | 5,1766 | 6,2507 | 3,1310 | 4,3313 | 3,0341 |
| Deux unités | 2,0102 | 3,6426 | 3,4636 | 3,7515 | 5,1781 | 6,2670 | 3,1161 | 4,4968 | 3,0300 |
| Net direct | 2,0102 | 12,9175 | 13,1382 | 12,7832 | 12,9326 | 15,7344 | 12,3523 | 10,4926 | 10,2671 |
| Net sans correction | 2,0102 | 3,6657 | 3,5386 | 3,7430 | 5,1869 | 6,3314 | 3,1309 | 4,0426 | 3,0479 |
| Net avec correction | 2,0102 | 3,6219 | 3,4605 | 3,7201 | 5,1371 | 6,2686 | 3,0909 | 4,1540 | 2,9671 |
| Médiane par seuils | 2,0102 | 3,7434 | 3,5077 | 3,8868 | 5,2619 | 6,1620 | 3,2582 | 5,1794 | 3,1298 |
| Exceptions fermes | 2,0102 | 3,6919 | 3,5726 | 3,7645 | 5,2347 | 6,2691 | 3,1748 | 4,1685 | 3,1137 |
| Deux unités + affiché physique | 2,0102 | 3,6288 | 3,4797 | 3,7196 | 5,1782 | 6,3008 | 3,0927 | 4,4020 | 2,9725 |
| Deux unités + net physique | 2,0102 | 3,6073 | 3,4316 | 3,7142 | 5,1207 | 6,2572 | 3,0757 | 4,2312 | 3,0236 |
| Décote Ridge affiché | 2,0102 | 3,6015 | 3,4449 | 3,6968 | 5,1442 | 6,3749 | 3,0451 | 4,2550 | 2,9054 |
| Décote Ridge net | 2,0102 | 3,5398 | 3,3667 | 3,6451 | 5,0226 | 6,1821 | 3,0097 | 4,2873 | 2,8706 |

### Estimation auxiliaire

Erreur absolue moyenne sur log(1 + prix), en MAD et en pourcentage du prix affiché normalisé. Les cibles nettes et affichées diffèrent.

| Recette | Cible | Log | MAD | % du prix |
|---|---:|---:|---:|---:|
| brut | affiche_normalise | 0,1944 | 28460,9911 | 19,8633 |
| Prix normalisé | affiche_normalise | 0,1941 | 28269,3866 | 19,9090 |
| Cylindrée normalisée | affiche_normalise | 0,1906 | 27748,8731 | 19,4480 |
| Deux unités | affiche_normalise | 0,1901 | 27586,1305 | 19,4937 |
| Net avec correction | net | 0,2297 | 41866,3097 | 19,6231 |
| Deux unités + affiché physique | affiche_normalise | 0,2383 | 44365,5836 | 21,5898 |
| Deux unités + net physique | net | 0,2297 | 41866,3097 | 19,6231 |
| Décote Ridge affiché | affiche_normalise | 0,1654 | 22929,1004 | 16,9594 |
| Décote Ridge net | net | 0,1563 | 20852,4876 | 15,0053 |

### Différences appariées entre variantes

| Témoin | Candidat | Gain | IC bas | IC haut | Plis gagnés |
|---|---:|---:|---:|---:|---:|
| Deux unités + affiché physique | Deux unités + net physique | 0,01632 | -0,01192 | 0,04401 | 4 |
| Deux unités | Deux unités + net physique | 0,02680 | -0,00453 | 0,05868 | 5 |
| Deux unités | Deux unités + affiché physique | 0,01048 | -0,02091 | 0,04183 | 4 |
| Décote Ridge affiché | Décote Ridge net | 0,04684 | 0,01757 | 0,07508 | 4 |
| Deux unités | Décote Ridge affiché | 0,03119 | -0,01384 | 0,07713 | 3 |
| Deux unités | Décote Ridge net | 0,07803 | 0,02968 | 0,12660 | 4 |
| Marché brut | Net sans correction | 0,05318 | 0,01998 | 0,08496 | 5 |
| Cylindrée normalisée | Deux unités | 0,00736 | -0,02215 | 0,03871 | 3 |
| Prix normalisé | Deux unités | 0,01873 | -0,01360 | 0,05024 | 4 |

### Probabilités et calibration

| Segment | Événement | Observé | Prédit | Brier | Maximum | Préd. > 50 % | Vrais positifs |
|---|---:|---:|---:|---:|---:|---:|---:|
| negociable | zero | 0,2035 | 0,1997 | 0,1155 | 0,8757 | 502 | 320 |
| negociable | jusqua_03 | 0,3437 | 0,3323 | 0,1613 | 0,9578 | 969 | 688 |
| negociable | exact_03 | 0,1402 | 0,1325 | 0,1048 | 0,7392 | 40 | 24 |
| ferme | positif | 0,1584 | 0,1608 | 0,1192 | 0,4984 | 0 | 0 |

## KFold 2025

### MAE et temps de calcul

| Recette | P1 | P2 | P3 | P4 | P5 | MAE | Gain | IC bas | IC haut | s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Marché brut | 3,49173 | 3,13776 | 3,21047 | 3,56228 | 3,29858 | 3,34017 | -0,02488 | -0,04219 | -0,00619 | 116 |
| Correction historique | 3,46694 | 3,09718 | 3,14858 | 3,55413 | 3,24199 | 3,30177 | 0,01352 | 0,00044 | 0,02706 | 220 |
| Référence stricte | 3,45425 | 3,11647 | 3,18513 | 3,57739 | 3,24316 | 3,31528 | 0,00000 | 0,00000 | 0,00000 | 284 |
| Prix normalisé | 3,41526 | 3,11817 | 3,11925 | 3,49729 | 3,25771 | 3,28154 | 0,03375 | 0,00446 | 0,06501 | 75 |
| Cylindrée normalisée | 3,43411 | 3,10031 | 3,13556 | 3,55407 | 3,22871 | 3,29055 | 0,02473 | -0,00611 | 0,05528 | 112 |
| Deux unités | 3,36639 | 3,10516 | 3,08831 | 3,51808 | 3,21988 | 3,25956 | 0,05572 | 0,02174 | 0,09232 | 95 |
| Net direct | 10,47520 | 11,06464 | 9,17544 | 11,24091 | 9,86581 | 10,36440 | -7,04912 | -7,40975 | -6,69329 | 44 |
| Net sans correction | 3,42186 | 3,12242 | 3,18097 | 3,51639 | 3,24278 | 3,29689 | 0,01840 | -0,01700 | 0,05310 | 121 |
| Net avec correction | 3,35369 | 3,08098 | 3,14880 | 3,55660 | 3,19576 | 3,26716 | 0,04812 | 0,00997 | 0,08408 | 298 |
| Médiane par seuils | 3,48982 | 3,18796 | 3,19263 | 3,63610 | 3,29482 | 3,36027 | -0,04498 | -0,09094 | -0,00231 | 141 |
| Exceptions fermes | 3,45425 | 3,11647 | 3,18513 | 3,57739 | 3,24316 | 3,31528 | 0,00000 | 0,00000 | 0,00000 | 285 |
| Deux unités + affiché physique | 3,32766 | 3,03101 | 3,04190 | 3,56280 | 3,22840 | 3,23835 | 0,07693 | 0,04412 | 0,11150 | 93 |
| Deux unités + net physique | 3,32220 | 3,07127 | 3,08028 | 3,46600 | 3,17663 | 3,22328 | 0,09200 | 0,05798 | 0,13009 | 92 |
| Décote Ridge affiché | 3,37319 | 3,08232 | 3,09638 | 3,45774 | 3,18005 | 3,23794 | 0,07734 | 0,03154 | 0,12716 | 77 |
| Décote Ridge net | 3,38856 | 3,06574 | 2,98304 | 3,41260 | 3,13689 | 3,19737 | 0,11791 | 0,07097 | 0,17035 | 78 |

### MAE par segment

Les colonnes par type de vendeur, ancienneté et kilométrage concernent les prix négociables. Les deux dernières colonnes portent sur tous les prix.

| Recette | Ferme | Négociable | Pro | Particulier | ≤ 2011 | Km absents | Km connus | Prix atypique | Cyl. atypique |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Marché brut | 2,0102 | 3,7629 | 3,6866 | 3,8093 | 5,3690 | 6,3626 | 3,2413 | 4,3299 | 3,2358 |
| Correction historique | 2,0102 | 3,7123 | 3,6155 | 3,7712 | 5,3262 | 6,3141 | 3,1903 | 4,3543 | 3,1809 |
| Référence stricte | 2,0102 | 3,7301 | 3,6198 | 3,7973 | 5,3328 | 6,3345 | 3,2076 | 4,2806 | 3,1822 |
| Prix normalisé | 2,0102 | 3,6857 | 3,5810 | 3,7493 | 5,2822 | 6,3355 | 3,1540 | 4,1269 | 3,1396 |
| Cylindrée normalisée | 2,0102 | 3,6975 | 3,5613 | 3,7804 | 5,2616 | 6,2391 | 3,1876 | 4,4528 | 3,0825 |
| Deux unités | 2,0102 | 3,6567 | 3,5599 | 3,7156 | 5,2639 | 6,2592 | 3,1346 | 4,3168 | 3,0717 |
| Net direct | 2,0102 | 13,0199 | 13,2888 | 12,8564 | 13,1455 | 15,5674 | 12,5089 | 10,4024 | 10,1594 |
| Net sans correction | 2,0102 | 3,7059 | 3,5799 | 3,7825 | 5,2303 | 6,3774 | 3,1699 | 4,2183 | 3,1507 |
| Net avec correction | 2,0102 | 3,6667 | 3,4952 | 3,7711 | 5,2022 | 6,3609 | 3,1262 | 4,3421 | 3,0951 |
| Médiane par seuils | 2,0102 | 3,7894 | 3,5739 | 3,9205 | 5,3411 | 6,2732 | 3,2911 | 5,0764 | 3,2632 |
| Exceptions fermes | 2,0102 | 3,7301 | 3,6198 | 3,7973 | 5,3328 | 6,3345 | 3,2076 | 4,2806 | 3,1822 |
| Deux unités + affiché physique | 2,0102 | 3,6287 | 3,5095 | 3,7013 | 5,1785 | 6,2425 | 3,1043 | 4,1782 | 3,0517 |
| Deux unités + net physique | 2,0102 | 3,6089 | 3,4709 | 3,6928 | 5,1283 | 6,2755 | 3,0739 | 4,2063 | 3,0826 |
| Décote Ridge affiché | 2,0102 | 3,6282 | 3,4990 | 3,7068 | 5,1921 | 6,2324 | 3,1057 | 4,3133 | 3,0010 |
| Décote Ridge net | 2,0102 | 3,5747 | 3,4599 | 3,6446 | 5,0870 | 6,2455 | 3,0389 | 4,3003 | 2,9616 |

### Estimation auxiliaire

Erreur absolue moyenne sur log(1 + prix), en MAD et en pourcentage du prix affiché normalisé. Les cibles nettes et affichées diffèrent.

| Recette | Cible | Log | MAD | % du prix |
|---|---:|---:|---:|---:|
| brut | affiche_normalise | 0,1941 | 28135,0841 | 19,8137 |
| Prix normalisé | affiche_normalise | 0,1933 | 27988,7336 | 19,8229 |
| Cylindrée normalisée | affiche_normalise | 0,1897 | 27475,3591 | 19,3768 |
| Deux unités | affiche_normalise | 0,1886 | 27256,3475 | 19,3098 |
| Net avec correction | net | 0,2310 | 42020,4843 | 19,6813 |
| Deux unités + affiché physique | affiche_normalise | 0,2393 | 44672,5200 | 21,6088 |
| Deux unités + net physique | net | 0,2310 | 42020,4843 | 19,6813 |
| Décote Ridge affiché | affiche_normalise | 0,1657 | 22934,7404 | 16,9003 |
| Décote Ridge net | net | 0,1562 | 20749,1190 | 14,9415 |

### Différences appariées entre variantes

| Témoin | Candidat | Gain | IC bas | IC haut | Plis gagnés |
|---|---:|---:|---:|---:|---:|
| Deux unités + affiché physique | Deux unités + net physique | 0,01508 | -0,01552 | 0,04806 | 3 |
| Deux unités | Deux unités + net physique | 0,03629 | 0,00667 | 0,06811 | 5 |
| Deux unités | Deux unités + affiché physique | 0,02121 | -0,00738 | 0,04808 | 3 |
| Décote Ridge affiché | Décote Ridge net | 0,04057 | 0,01071 | 0,07405 | 4 |
| Deux unités | Décote Ridge affiché | 0,02163 | -0,02598 | 0,07285 | 3 |
| Deux unités | Décote Ridge net | 0,06220 | 0,01314 | 0,11089 | 4 |
| Marché brut | Net sans correction | 0,04328 | 0,01033 | 0,07621 | 5 |
| Cylindrée normalisée | Deux unités | 0,03099 | -0,00236 | 0,06408 | 4 |
| Prix normalisé | Deux unités | 0,02197 | -0,00917 | 0,05321 | 4 |

### Probabilités et calibration

| Segment | Événement | Observé | Prédit | Brier | Maximum | Préd. > 50 % | Vrais positifs |
|---|---:|---:|---:|---:|---:|---:|---:|
| negociable | zero | 0,2035 | 0,2017 | 0,1168 | 0,8599 | 491 | 315 |
| negociable | jusqua_03 | 0,3437 | 0,3322 | 0,1633 | 0,9367 | 970 | 683 |
| negociable | exact_03 | 0,1402 | 0,1305 | 0,1067 | 0,6809 | 31 | 19 |
| ferme | positif | 0,1584 | 0,1580 | 0,1200 | 0,4671 | 0 | 0 |

## Vendeurs séparés

### MAE et temps de calcul

| Recette | P1 | P2 | P3 | P4 | P5 | MAE | Gain | IC bas | IC haut | s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Marché brut | 3,47571 | 3,14835 | 3,34776 | 3,18536 | 3,48941 | 3,32932 | -0,04332 | -0,06230 | -0,02458 | 91 |
| Correction historique | 3,45488 | 3,13763 | 3,30862 | 3,17149 | 3,40738 | 3,29600 | -0,01000 | -0,02326 | 0,00221 | 178 |
| Référence stricte | 3,42116 | 3,10497 | 3,29013 | 3,17944 | 3,43430 | 3,28600 | 0,00000 | 0,00000 | 0,00000 | 240 |
| Prix normalisé | 3,42993 | 3,02804 | 3,38460 | 3,18086 | 3,39461 | 3,28361 | 0,00240 | -0,03201 | 0,03510 | 187 |
| Cylindrée normalisée | 3,41136 | 3,06789 | 3,26483 | 3,17779 | 3,35010 | 3,25439 | 0,03161 | -0,00132 | 0,06416 | 99 |
| Deux unités | 3,43302 | 2,99620 | 3,29439 | 3,18473 | 3,36568 | 3,25480 | 0,03120 | -0,00244 | 0,06343 | 116 |
| Net direct | 10,42604 | 9,51831 | 11,61315 | 9,97344 | 10,09839 | 10,32587 | -7,03986 | -7,40087 | -6,68929 | 45 |
| Net sans correction | 3,47341 | 3,06742 | 3,34453 | 3,18040 | 3,42956 | 3,29907 | -0,01306 | -0,05220 | 0,02566 | 130 |
| Net avec correction | 3,46510 | 3,02263 | 3,28897 | 3,18934 | 3,39290 | 3,27179 | 0,01421 | -0,02609 | 0,05555 | 329 |
| Médiane par seuils | 3,49357 | 3,12936 | 3,40570 | 3,25882 | 3,46170 | 3,34983 | -0,06383 | -0,11163 | -0,01890 | 138 |
| Exceptions fermes | 3,42116 | 3,10497 | 3,29013 | 3,17944 | 3,43430 | 3,28600 | 0,00000 | 0,00000 | 0,00000 | 241 |
| Deux unités + affiché physique | 3,49012 | 2,98543 | 3,28424 | 3,15517 | 3,36562 | 3,25612 | 0,02989 | -0,00703 | 0,06647 | 98 |
| Deux unités + net physique | 3,44824 | 3,00045 | 3,28003 | 3,10327 | 3,34007 | 3,23441 | 0,05159 | 0,01448 | 0,08711 | 98 |
| Décote Ridge affiché | 3,46400 | 2,93376 | 3,15041 | 3,13778 | 3,24455 | 3,18610 | 0,09990 | 0,05388 | 0,14897 | 111 |
| Décote Ridge net | 3,45100 | 2,93586 | 3,16813 | 3,14900 | 3,29330 | 3,19946 | 0,08654 | 0,03310 | 0,14061 | 104 |

### MAE par segment

Les colonnes par type de vendeur, ancienneté et kilométrage concernent les prix négociables. Les deux dernières colonnes portent sur tous les prix.

| Recette | Ferme | Négociable | Pro | Particulier | ≤ 2011 | Km absents | Km connus | Prix atypique | Cyl. atypique |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Marché brut | 2,0102 | 3,7486 | 3,7001 | 3,7781 | 5,3096 | 6,2779 | 3,2412 | 4,3754 | 3,2466 |
| Correction historique | 2,0102 | 3,7047 | 3,6197 | 3,7564 | 5,2418 | 6,1805 | 3,2080 | 4,1944 | 3,1790 |
| Référence stricte | 2,0102 | 3,6915 | 3,6145 | 3,7384 | 5,2238 | 6,1693 | 3,1944 | 4,2018 | 3,1698 |
| Prix normalisé | 2,0102 | 3,6884 | 3,5946 | 3,7454 | 5,3076 | 6,2848 | 3,1675 | 4,2340 | 3,3217 |
| Cylindrée normalisée | 2,0102 | 3,6499 | 3,5291 | 3,7233 | 5,1730 | 6,2233 | 3,1336 | 4,4925 | 3,0076 |
| Deux unités | 2,0102 | 3,6504 | 3,5148 | 3,7329 | 5,2031 | 6,1875 | 3,1414 | 4,2742 | 3,0177 |
| Net direct | 2,0102 | 12,9692 | 13,1975 | 12,8303 | 12,9409 | 15,7109 | 12,4191 | 10,4079 | 10,3453 |
| Net sans correction | 2,0102 | 3,7088 | 3,5603 | 3,7990 | 5,2868 | 6,4306 | 3,1627 | 4,3188 | 3,2033 |
| Net avec correction | 2,0102 | 3,6728 | 3,4809 | 3,7896 | 5,2342 | 6,3425 | 3,1372 | 4,2444 | 3,1375 |
| Médiane par seuils | 2,0102 | 3,7757 | 3,5327 | 3,9235 | 5,3068 | 6,2802 | 3,2732 | 5,1900 | 3,2192 |
| Exceptions fermes | 2,0102 | 3,6915 | 3,6145 | 3,7384 | 5,2238 | 6,1693 | 3,1944 | 4,2018 | 3,1698 |
| Deux unités + affiché physique | 2,0102 | 3,6522 | 3,5227 | 3,7309 | 5,1617 | 6,2406 | 3,1328 | 4,2571 | 3,0712 |
| Deux unités + net physique | 2,0102 | 3,6236 | 3,4882 | 3,7059 | 5,1237 | 6,2558 | 3,0954 | 4,2962 | 3,1634 |
| Décote Ridge affiché | 2,0102 | 3,5599 | 3,4209 | 3,6444 | 5,0535 | 6,1988 | 3,0304 | 4,0921 | 3,0610 |
| Décote Ridge net | 2,0102 | 3,5775 | 3,4242 | 3,6708 | 5,0605 | 6,2862 | 3,0340 | 4,0982 | 3,0313 |

### Estimation auxiliaire

Erreur absolue moyenne sur log(1 + prix), en MAD et en pourcentage du prix affiché normalisé. Les cibles nettes et affichées diffèrent.

| Recette | Cible | Log | MAD | % du prix |
|---|---:|---:|---:|---:|
| brut | affiche_normalise | 0,1945 | 28174,9681 | 19,9363 |
| Prix normalisé | affiche_normalise | 0,1940 | 28076,3554 | 19,9681 |
| Cylindrée normalisée | affiche_normalise | 0,1896 | 27536,1752 | 19,4118 |
| Deux unités | affiche_normalise | 0,1893 | 27417,3137 | 19,4461 |
| Net avec correction | net | 0,2303 | 41922,3693 | 19,6770 |
| Deux unités + affiché physique | affiche_normalise | 0,2389 | 44625,7291 | 21,6517 |
| Deux unités + net physique | net | 0,2303 | 41922,3693 | 19,6770 |
| Décote Ridge affiché | affiche_normalise | 0,1663 | 22878,0114 | 17,0292 |
| Décote Ridge net | net | 0,1568 | 20725,7442 | 15,0370 |

### Différences appariées entre variantes

| Témoin | Candidat | Gain | IC bas | IC haut | Plis gagnés |
|---|---:|---:|---:|---:|---:|
| Deux unités + affiché physique | Deux unités + net physique | 0,02170 | -0,00629 | 0,04939 | 4 |
| Deux unités | Deux unités + net physique | 0,02039 | -0,01494 | 0,05554 | 3 |
| Deux unités | Deux unités + affiché physique | -0,00131 | -0,03397 | 0,03111 | 4 |
| Décote Ridge affiché | Décote Ridge net | -0,01336 | -0,04194 | 0,01493 | 1 |
| Deux unités | Décote Ridge affiché | 0,06870 | 0,02246 | 0,11812 | 4 |
| Deux unités | Décote Ridge net | 0,05534 | 0,00306 | 0,10951 | 4 |
| Marché brut | Net sans correction | 0,03025 | -0,00521 | 0,06497 | 5 |
| Cylindrée normalisée | Deux unités | -0,00041 | -0,03293 | 0,03069 | 1 |
| Prix normalisé | Deux unités | 0,02881 | -0,00421 | 0,06510 | 3 |

### Probabilités et calibration

| Segment | Événement | Observé | Prédit | Brier | Maximum | Préd. > 50 % | Vrais positifs |
|---|---:|---:|---:|---:|---:|---:|---:|
| negociable | zero | 0,2035 | 0,2034 | 0,1167 | 0,8710 | 514 | 318 |
| negociable | jusqua_03 | 0,3437 | 0,3335 | 0,1623 | 0,9369 | 979 | 685 |
| negociable | exact_03 | 0,1402 | 0,1302 | 0,1055 | 0,7242 | 47 | 27 |
| ferme | positif | 0,1584 | 0,1589 | 0,1172 | 0,4877 | 0 | 0 |
