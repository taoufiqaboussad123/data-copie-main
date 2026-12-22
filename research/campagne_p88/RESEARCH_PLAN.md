# P88 — Plan de recherche et décision finale après pilote

## Décision

1. **Stacking global : arrêter.** Les poids convexe optimisés sur les mêmes OOF gagnent moins de 0,001 MAE autour de T4.
2. **Gating conditionnel : ne pas engager une campagne lourde.** Le gate km manquant est inférieur à 0,02 et son bootstrap vendeur couvre zéro sur les deux seeds; il est post-sélectionné et non confirmatoire.
3. **Régression ordinale partagée : rejeter cette formulation.** Le pilote fixe se dégrade de 0,88196 MAE vs T4, 0/5 plis gagnés, IC vendeur entièrement négatif. Ne pas régler les paramètres sur ces plis.
4. **T4 reste la référence locale.** Le score public 2,90427 est distinct des validations locales et n’est pas utilisé pour le réglage.

## Ce qui pourrait justifier une nouvelle campagne

Les 492 anciens négociables sans kilométrage représentent environ 21 % de l’erreur absolue T4, mais S11 ne gagne que légèrement sur ce segment et le gate simple n’apporte pas 0,02. Les reconstructions de prix de marché et de comparables ont déjà été examinées dans P7/P23/P30/P36/P54/P68/P70/P76–P80; les régressions distributionnelles ont été étudiées dans P14/P22/P29/P69/P83. Pas de reprise par simple renommage.

Réouvrir une piste seulement si elle formule un signal inédit, disponible au test, et un potentiel estimé >0,02. Produire les prédictions de base imbriquées dans les plis du gate; les OOF d’autres partitions ne suffisent pas, car leurs modèles peuvent avoir appris sur les cibles du pli externe du gate. Enregistrer avant calcul le protocole, les seuils, les transformations, le seed et les règles d’arrêt.

Aucun modèle n’est actuellement retenu comme candidat P88. Aucune confirmation indépendante n’a été effectuée; aucune soumission Kaggle n’a eu lieu.
