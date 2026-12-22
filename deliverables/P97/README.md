# P97 — routage vers l'expert géographique

Ce package se décompresse à côté des dossiers extraits de P92_P96_ALL_RESULTS.zip.

## Rejouer le candidat sélectionné
Le dossier root est le dépôt d'origine contenant data/ et research/. Le cache-root est la racine des dossiers p95_work/ et p96_work/ issus de l'archive P92–P96. P96_DIR contient les deux OOF P96.

```bash
python deliverables/P97/p97_run.py --root CHEMIN_DEPOT --cache-root CHEMIN_ARCHIVE_EXTRAITE --p96-dir CHEMIN_P96 --p96-candidate CHEMIN_CSV_P96 --output NOUVEAU_DOSSIER_P97 --predict
```

Avec --predict, le CSV n'est généré que si le gain est positif sur les deux seeds et l'IC conditionnel est positif, avec au moins 8 plis gagnants. Sans --predict : OOF et résultats uniquement. Le dossier de sortie doit être neuf ; aucune soumission. Le modèle sélectionné est un routage fixe exploratoire, pas un arbre automatique.

Les scripts expérimentaux dans p97_work/ utilisent la structure historique ROOT/artifacts/data et ROOT/artifacts/research ; régler ces chemins selon votre repo. Ils dépendent de deliverables/P96, p95_work et p96_work. L'arbre moe_v1 comporte un défaut de critère de séparation, documenté dans le rapport ; la version moe.py actuelle corrige le critère et allège la liste d'experts. Les sorties historiques sont conservées. Les fichiers refpred_v2 sont utiles pour rejouer les variantes de gating sans réentraîner leurs experts. Aucun ID comme feature ; seller_id sert au regroupement. n_messages exclu.
