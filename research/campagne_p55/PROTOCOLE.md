# P55 · Disponibilité conjointe sur les anciens négociables sans km

## Préenregistrement

Segment fixé avant calcul : prix négociable, année ≤ 2011, kilométrage absent. Comparer S11, P54 restreint au segment, une correction économique régularisée et cette correction enrichie de la disponibilité conjointe. Aucun kilométrage n’est imputé. Aucun paramètre n’est sélectionné sur les plis externes.

Utiliser les cinq plis 220319. Les OOF S11 et P54 sont alignées par identifiant. Pour chaque pli, réutiliser exclusivement le quart interne tenu à part de P53, ses indices et ses prédictions S11, produites avec les trois autres quarts du train externe. Vérifier les partitions et la provenance du code P53. Les résidus de calibration sont donc indépendants des cibles externes. Les références de prix sont calculées sur les trois quarts internes uniquement, puis appliquées au quart de calibration et au pli externe.

Référence de prix : moyenne de log-prix normalisé, régularisée hiérarchiquement global → marque → marque/modèle → marque/modèle/année, avec 30, 20 et 10 observations fictives. Écart = log-prix affiché moins référence. Aucune cible de remise n’entre dans cette référence.

Correction économique : régression quantile médiane L1 des résidus S11 internes sur écart de prix, âge relatif à 2011, cylindrée normalisée, puissance fiscale, nombre de photos, type de vendeur, indicateur km absent, indicateur ancien et interaction écart × ancien. Apprendre sur les négociables du quart interne, poids 3 pour le segment et 1 ailleurs. Standardiser sur ce quart uniquement. Alpha fixe 0,10. La variante conjointe ajoute les indicateurs version absente, coloris absent, entretien absent, fiche technique incomplète (carburant, carrosserie, places ou portes manquants), leur nombre, et leurs interactions avec l’écart de prix. Les absences ne signalent pas nécessairement une anomalie du véhicule.

Appliquer la moitié de la correction prédite à S11 uniquement dans le segment, bornée à [0,100]. P54 restreint reprend la prédiction P54 externe déjà construite et conserve S11 ailleurs. Les prix fermes restent inchangés. Aucun réglage après lecture des résultats.

Mesurer MAE globale et par segment, gains par pli, bootstrap apparié par vendeur 5 000 tirages, couverture et stabilité. Les comparaisons sont exploratoires sur des plis déjà utilisés. Pilote du premier pli, plafond 900 s. S11 interne est entraîné sur 3 000 lignes et S11 externe sur 4 000, ce qui peut limiter le transfert des résidus.
