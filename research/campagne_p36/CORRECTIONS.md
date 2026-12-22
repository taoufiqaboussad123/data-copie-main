# Corrections de P36

Le premier pilote a échoué après la résolution du témoin à cause d'une multiplication matricielle avec une matrice d'interactions vide. Aucun score n'a été obtenu lors de cet échec. Le code a été corrigé pour ignorer le terme absent.

Un premier passage complet a ensuite été exécuté par erreur sur tous les prix, alors que PLAN.md impose d'apprendre la médiane sur les seuls négociables. Il imposait aussi zéro aux prix fermes alors que le plan demande de conserver S9. Ces sorties et le code correspondant sont conservés dans [initial_all_rows](initial_all_rows/). **Ce passage est invalide pour décider et ne doit pas être utilisé.** Les scores n'ont pas servi à régler les paramètres.

Le passage retenu filtre les négociables avant tout ajustement du design et du solveur et conserve exactement S9 sur les prix fermes. S9 présente quelques prédictions non nulles sur ces lignes. Les sources de prix restent ajustées sur le train externe complet, comme dans le plan. Les sorties finales à la racine correspondent à cette correction. Les pénalités, les graines et les variantes restent inchangées.

La première version du protocole mentionnait à tort zéro sur les fermes. La règle de PLAN.md prévaut. L'analyse vérifie désormais la parité avec S9 sur ces lignes.
