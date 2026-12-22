# Corrections méthodologiques appliquées à P20-A

Cette note ajoute des contrôles à P20 sans effacer ni réécrire les résultats historiques P19.

1. **État isolé entre variantes.** Ne pas remplacer `dec.design`, muter `val.T` ou `val.Y`, ni conserver des arrays de prédictions réutilisés entre branches. P20-A passe des copies locales de données/features et construit une fonction d’auxiliaire avec des sorties distinctes par variante.
2. **Cible de validation inerte.** L’entrée `discount` de chaque pli externe tenu à l’écart est masquée avant l’appel aux fonctions de modèle. La vérité est gardée dans un array séparé, inaccessible aux auxiliaires.
3. **Nesting explicite du correcteur.** Les composantes A/B/G et les prédictions HGB d’apprentissage du correcteur sont recalculées uniquement à partir du sous-pli d’apprentissage correspondant; aucune transformation ou cible d’un autre pli n’est recyclée.
4. **Identité algébrique contrôlée.** À matrices et partitions Ridge égales, comparer numériquement la prédiction d’un Ridge sur `log(P)+log(1−Y/100)` à la somme des deux prédictions Ridge séparées. Le contrôle pré-HGB a révélé un écart LSQR de 5,23e−5 à tolérance 1e−6 : cette différence vient de l’arrêt itératif distinct des trois cibles. Conserver les réglages Ridge demandés, enregistrer les écarts par pli et interrompre au-delà de 1e−3; ne pas présenter les sorties calculées comme une égalité exacte.
5. **Parité des témoins.** Appeler le lanceur historique S5 lui-même pour produire le témoin, au lieu de le réimplémenter. P12 est formé de ce S5 et du S6 rang 2 à poids inchangé 50/50.
6. **Comparaisons multiples.** Les deux gains candidats contre S5 sont couverts conjointement par une borne bootstrap max-|t| par vendeur, en plus des IC percentiles individuels.

Aucun fichier de P19, résultat scientifique antérieur, soumission, partition réservée ni archive S7 n’est modifié.

7. **Alignement des plis.** Le premier écrivain des points de contrôle concaténait les étiquettes de pli par bloc, alors que les prédictions étaient indexées par ligne. Le code final écrit `fold_id[held] = fold`. Les points de contrôle ont été repris par index; l’archive finale et `p20a_oof_aligned.npz` utilisent cet alignement. Les scores par pli sont recalculés à partir des indices KFold.
8. **Reprise et budget.** Après quatre plis, le processus a été interrompu et le dernier pli repris depuis le point de contrôle, sans recalcul des quatre premiers. Le rapport de synthèse signale que les maxima internes détaillés des quatre premiers plis n’ont pas été persistés; les contrôles de seuil avaient réussi.
