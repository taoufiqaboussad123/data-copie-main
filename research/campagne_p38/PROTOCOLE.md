# P38 · Préenregistrement

Référence S9 effective, OOF 220319. Comparaison factorielle de HGB quantile 0,5, LightGBM L1 et CatBoost MAE, sur base P37 et toutes les variables admissibles, avec et sans Z. Les deux ablations sans Z isolent son apport dans chaque représentation. Aucun mélange, correcteur, modèle de prix ou réglage sur les plis externes.

Historique vérifié dans P24, P32 et P37. P24 et P32 incluaient des auxiliaires économiques appris. P37 utilisait des SVR. Les essais directs ci-dessous, avec les références de médianes P37 et sans auxiliaire appris, ne reproduisent pas une configuration strictement identique.

Les cinq plis externes 220319 restent communs. Deux plis internes par train externe, graine 380038 + numéro du pli. Pour chaque famille, choisir entre deux capacités sur la seule représentation complète avec Z, puis réutiliser ce choix pour ses quatre ablations. Cela maintient les paramètres identiques au sein des comparaisons de représentations et de Z. Choix sur MAE négociable regroupée, égalités en faveur de la petite capacité.

HGB quantile 0,5, 150 ou 300 itérations, 15 feuilles, taux 0,08, minimum 25, L2 3. LightGBM L1, 200 ou 400 arbres, 15 feuilles, taux 0,05, minimum 25, L2 5. CatBoost MAE, 200 ou 400 arbres, profondeur 5, taux 0,05, L2 5. Graines 380000 + pli, CPU quatre threads, sans arrêt précoce externe.

Base P37, indicateur de km absent et Z en option. Complet, tous les champs officiels sauf id, discount et messages, unités corrigées, log prix et indicateur de km absent. Les identifiants de vendeur sont des catégories disponibles, jamais des cibles. Catégories nettoyées et regroupées dans le train négociable, au plus 200 modalités fréquentes par champ, au moins deux occurrences. Absences explicites et modalités restantes regroupées. Même regroupement pour les trois familles, encodage catégoriel natif des estimateurs. Les modalités inédites rejoignent le groupe rare. Les numériques manquants restent natifs.

Z suit P37. Médiane log-prix par année, années ≤ 2002 regroupées, puis médiane de l'écart par marque–modèle si au moins cinq références. Les fermes participent aux références. Dans chaque train courant, les quatre blocs historiques disponibles produisent les Z hors bloc. Pour la validation, utiliser uniquement le train courant. Refaire les références dans chaque train interne. Année inconnue, médiane globale.

Prédire les négociables, zéro sur les fermes. Mesurer MAE globale et par pli, segments, temps et contrastes appariés entre familles à représentation et Z identiques, complet contre base et Z contre sans Z. Bootstrap de 5 000 tirages par vendeur, graine 380001, pondéré par annonce. Bornes bilatérales corrigées Bonferroni sur les contrastes prévus. Comparaison à S9 exploratoire. Exiger pour toute promotion gain ≥ 0,03, 4/5 plis favorables et borne corrigée positive. Pas de confirmation sur les plis réservés.

Pilote sur le premier train interne, réutilisé. Estimer le coût avant de poursuivre, marge de 20 %. Plafond du processus 550 s sur 600 s autorisées. En cas de coût excessif, arrêter et documenter les essais incomplets.
