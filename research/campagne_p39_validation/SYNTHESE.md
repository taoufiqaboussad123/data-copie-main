# P39 · Peut-on faire confiance à notre validation ?

**Oui pour départager S9 et les modèles directs. Pour des gains de quelques centièmes, il faut une confirmation séparée.** S9 reste la référence, avec 3,09992 en validation locale et 3,01505 sur le classement public communiqué.

## Le test ressemble-t-il aux plis locaux ?

Prenons une annonce professionnelle du test. Dans 1 175 cas sur 1 176, le vendeur a déjà publié dans le train. Pour les particuliers, aucun des 1 824 vendeurs test n'y apparaît. Les cinq plis actuels reproduisent ce contraste. Séparer absolument tous les vendeurs reviendrait à demander au modèle de découvrir chaque professionnel, alors que cette situation concerne une seule annonce professionnelle du test.

Une différence se voit quand on recherche la même marque, le même modèle et la même année.

| Annonce à prédire | Références disponibles | Un véhicule du même triplet existe |
|---|---:|---:|
| Validation locale | 4 000 | 77,64 % |
| Test, en prenant les mêmes groupes de référence | 4 000 | 76,85 % |
| Test, avec tout le train | 5 000 | 81,43 % |

Les 1 000 annonces supplémentaires expliquent l'essentiel de l'écart de couverture. On ne peut pas traduire ce surplus en points de MAE sans nouvelles évaluations étiquetées.

## Le classement des modèles changerait-il avec la composition du test ?

Le test compte un peu moins de voitures anciennes, mais aussi moins de professionnels. Ces différences jouent en sens opposés. Pour mesurer leur effet, on a repris les erreurs déjà connues du train et changé le poids de chaque groupe. Par exemple, si un groupe représente 10 % du test, son erreur moyenne compte pour 10 % dans le calcul.

| Modèle | MAE locale | MAE locale avec les proportions test de 16 groupes |
|---|---:|---:|
| S9 | **3,09992** | **3,07146** |
| SVR P37 | 3,48912 | 3,45836 |
| CatBoost P38 | 3,49061 | 3,46141 |

Les groupes croisent type de vendeur, prix ferme, année ancienne ou récente et disponibilité du kilométrage. La deuxième colonne chiffrée est une simulation sur les erreurs locales. Elle ne fournit pas le score Kaggle. Les 19 variantes de pondération examinées laissent plus de 0,38 point d'avance à S9 sur les deux candidats.

Les négociables **avec kilométrage connu** expliquent à eux seuls environ 88 % du retard du SVR et 91 % de celui de CatBoost. Les annonces anciennes sans km restent difficiles pour tout le monde, mais ne sont pas la cause principale de cet écart.

## Qu'avons-nous pu rejeter trop vite ?

- **Un petit gain peut être réel.** S9 gagne 0,02267 sur S8 dans les mêmes plis et les gagne tous. Le seuil historique de 0,03 aurait suffi à l'écarter. À l'inverse, la meilleure variante P31 gagne 0,00844 sur S9, mais seulement 0,00038 si l'on retire le premier pli.
- **Une expérience incomplète laisse une question ouverte.** P28 ne dispose que d'un pli corrigé. P25-bis a choisi les paramètres avec une version simplifiée de la recette. Ces résultats ne suffisent pas à condamner toute une hypothèse.
- **Une colonne présente peut être presque inutilisée.** Parmi 2 499 négociables avec une version renseignée, 37 seulement gardent leur libellé comme catégorie distincte dans P38. La comparaison ne tranche donc pas la valeur du texte détaillé.

Aucune fuite de cible externe n'a été identifiée dans les chemins inspectés de S9, P37 et P38. Le risque principal vient du nombre de décisions déjà prises sur les mêmes 5 000 réponses. À force de comparer les résultats, on peut finir par retenir des choix qui profitent aux particularités de ces plis.

## Deux actions proposées

1. **Garder les cinq plis actuels pour explorer.** Comparer les modèles sur les mêmes annonces et distinguer les résultats défavorables, incertains et incomplets.
2. **Après autorisation, confirmer uniquement S9 fixe contre S8.** Geler la recette avant toute ouverture des réserves. Lire les résultats une fois tous les blocs terminés. Une réussite montrerait que l'avantage résiste à de nouveaux découpages des mêmes annonces. Seules des observations inédites permettraient une confirmation entièrement indépendante.

Aucun entraînement n'a été lancé. Les réserves 8173 et 9029 restent intactes. Le règlement complet et le dictionnaire officiel ne sont pas disponibles localement. La méthode de constitution du test demeure donc inconnue. Aucune recherche Internet ni tentative de retrouver les partitions publiques ou privées.

[Rapport scientifique](RAPPORT.md) · [Protocole proposé](PLAN.md) · [Détail des calculs](diagnostic.json)
