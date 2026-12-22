"""Génère le rapport autonome et ses graphiques à partir des sorties de audit.py."""
from pathlib import Path
import pandas as pd,numpy as np,json,html
D=Path(__file__).resolve().parent
def data(name): return pd.read_csv(D/(name+'.csv'))
def fr(x,n=1):return f'{x:,.{n}f}'.replace(',',' ').replace('.',',')
def pct(x):return fr(100*x)+' %'
def fmt(x):
 if pd.isna(x):return '—'
 if isinstance(x,float):return fr(x,2)
 return html.escape(str(x))
def table(header, rows):
 return '<div class="scroll"><table><thead><tr>'+''.join('<th>'+x+'</th>' for x in header)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+fmt(x)+'</td>' for x in row)+'</tr>' for row in rows)+'</tbody></table></div>'
def bars(title,labels,series,maximum,dec=1,unit=''):
 body='<figure><figcaption>'+title+'</figcaption><div class="legend">'+''.join(f'<span class="c{i}">● {name}</span>' for i,(name,_) in enumerate(series))+'</div>'
 for j,lab in enumerate(labels):
  body+='<div class="row"><div>'+lab+'</div><div>'
  for i,(_,v) in enumerate(series):
   x=v[j]
   body+=f'<div class="line"><div class="rail"><i class="b{i}" style="width:{100*abs(x)/maximum:.3f}%"></i></div><b>{fr(x,dec)}{unit}</b></div>'
  body+='</div></div>'
 return body+'</figure>'
def heat(title,x,rows,columns,field,limit):
 text='<figure><figcaption>'+title+'</figcaption><div class="scroll"><table><thead><tr><th></th>'+''.join('<th>'+v+'</th>' for v in columns)+'</tr></thead><tbody>'
 for j,label in enumerate(rows):
  text+='<tr><td>'+label+'</td>'
  for k in range(len(columns)):
   r=x.iloc[j*len(columns)+k];v=r[field]
   text+=f'<td style="background:rgba(15,134,133,{.07+.51*v/limit:.2f})"><strong>{pct(v)}</strong><br><small>n = {int(r.n)}</small></td>'
  text+='</tr>'
 return text+'</tbody></table></div></figure>'
out=['''<!doctype html><html lang="fr"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>NHXDS · P16 · Anatomie des erreurs</title>
<style>
*{box-sizing:border-box}body{margin:0 auto;max-width:1020px;background:#f3f5f4;color:#142f41;font:16px/1.55 "Segoe UI",Arial,sans-serif;padding:24px}
header,section{background:white;border-radius:16px;padding:clamp(18px,4vw,40px);margin:0 0 18px}header{background:#102e42;color:white}h1,h2,h3{line-height:1.15;margin:8px 0 16px;letter-spacing:-.035em}h1{font-size:clamp(30px,5vw,52px)}h2{font-size:clamp(23px,3vw,32px)}h3{font-size:21px}p{margin:12px 0}em{font-style:normal;color:#087873;font-weight:650}.tag{font-size:12px;letter-spacing:2px;font-weight:750;color:#13756f}header .tag{color:#80e4cd}.stats{display:flex;gap:25px;flex-wrap:wrap;margin-top:26px}.stats b{font-size:28px;display:block;color:#9be6dc}a{color:#126f70}figure{margin:20px 0;padding:18px 15px;border:1px solid #dfe7e7;border-radius:12px;break-inside:avoid}figcaption{font-weight:700;font-size:17px}
.legend{display:flex;gap:18px;flex-wrap:wrap;font-size:14px;margin:8px 0 14px}.row,.line{display:grid;align-items:center}.row{grid-template-columns:30% 1fr;gap:12px;font-size:14px;margin:10px 0}.line{grid-template-columns:1fr 78px;text-align:right;font-variant-numeric:tabular-nums}.rail{background:#edf1f2;border-radius:3px;height:11px}i{display:block;height:100%;border-radius:3px}.b0{background:#10847f}.b1{background:#da7844}.b2{background:#476491}.c0{color:#096865}.c1{color:#aa4917}.c2{color:#355287}.scroll{overflow:auto;margin:14px 0}table{width:100%;border-collapse:collapse;font-size:14px;font-variant-numeric:tabular-nums}th,td{padding:8px;text-align:right;border-bottom:1px solid #dfe8e7;white-space:nowrap}th{background:#e9efef}td:first-child,th:first-child{text-align:left}small,.note{color:#496070;font-size:14px}.call{border-left:4px solid #db7d4e;background:#fff5ee;padding:12px 16px;margin:16px 0}code{font-size:14px}nav{margin:10px 0 20px;line-height:2}nav a{margin-right:16px}@media print{body{padding:0;background:white;font-size:11pt}section{break-before:page;padding:10px}header{color:#123;background:white}header .tag,.stats b{color:#086962}nav{display:none}*{print-color-adjust:exact}td,th{padding:5px}}
</style><header><div class="tag">NHXDS &nbsp; / &nbsp; P16 &nbsp; / &nbsp; 14 DÉCEMBRE 2026</div><h1>Anatomie des erreurs de remise</h1><p>Le prix et l’entretien ne racontent pas la même histoire. À configuration comparable, les prix changent peu avec l’entretien déclaré, alors que les remises se séparent.</p><div class="stats"><div><b>5 000</b>annonces avec cible</div><div><b>3 000</b>annonces de test</div><div><b>3,15903</b>MAE P12 hors pli</div><div><b>0</b>nouvel entraînement</div></div></header>
<nav><a href="#a1">Entretien</a><a href="#a2">Photos</a><a href="#a3">Comparables</a><a href="#a4">Km absents</a><a href="#a5">Vendeurs</a><a href="#a6">Encodage</a><a href="#a7">Arrondis</a><a href="#a8">Erreurs</a><a href="#a9">Information absente</a><a href="#a10">Validation</a><a href="#a11">Pistes</a></nav>
<section><h2>Mode de lecture</h2><p>Chaque constat est descriptif. Les hypothèses sont signalées en orange. Une remise et une erreur sont exprimées en points de pourcentage du prix demandé. « Ancien » signifie immatriculé en 2011 ou avant. Le résidu est la remise observée moins la prévision. Un signe positif indique une sous-estimation.</p>
<p>Les prix inférieurs à 1 000 sont multipliés par 1 000 et les cylindrées supérieures à 10 divisées par 1 000 dans une copie, selon P1. Les paires regroupent les annonces de vendeurs différents de même marque, modèle, année, cylindrée normalisée, carburant et boîte renseignés. Chaque paire compte une fois par analyse, une annonce peut contribuer à plusieurs paires.</p>
<p>Les IC à 95 % sont des percentiles de 4 000 rééchantillonnages par vendeur pour les annonces et par marque–modèle pour les paires. Ils ne couvrent ni les essais multiples ni le réentraînement. Dans les paires, une dépendance entre modèles via un même professionnel peut subsister. Les deux membres peuvent provenir de plis distincts. Des contrôles dans le même pli sont signalés séparément.</p>
<p class="note">Les 5 000 prévisions sont les moyennes des sorties archivées de P9 λ=1 et P10 rang 2, alignées par index, hors pli sur 947123. Toutes les statistiques de remise viennent du train. Le test est utilisé uniquement pour décrire les variables disponibles. Aucun résultat public ne guide la sélection.</p></section>''']
def sec(n,title):out.append(f'<section id="a{n}"><div class="tag">P16 &nbsp; / &nbsp; {n:02}</div><h2>{title}</h2>')
def p(text):out.append('<p>'+text+'</p>')
def close(text,names):
 out.append('<div class="call"><strong>Interprétation et limite.</strong> '+text+'</div><div class="note">Tables associées · '+' · '.join(names.split())+'</div></section>')
sec(1,'Un historique déclaré « non » laisse un écart après P12')
p('Sur 289 paires négociables provenant de 117 modèles, 219 annonces « non » sont comparées à 250 « oui ». Le ratio médian de prix est proche de 1 (−0,7 %), contre +0,35 % sur les 129 paires du test. La remise diffère davantage. Le champ <code>service_history</code> décrit une déclaration, sans preuve sur l’état réel du véhicule.')
h=data('contrastes').query("table=='train' and contraste=='entretien' and restriction in ['nego','strict','meme_pli']")
out.append(bars('Écart moyen de remise, « non » moins « oui »',['Négociables · 289 paires','Même type et km proches · 78','Même pli de validation · 54'],[('Observé',h.y.tolist()),('P12',h.p12.tolist())],4.5,2))
p('L’écart résiduel moyen est de <em>+1,42 point [0,58 à 2,25]</em>. À type de vendeur identique et kilométrages connus distants d’au plus 30 000 km, il tombe à +0,78 [−0,42 à 1,94]. Le contrôle du même pli donne +2,14 [0,69 à 3,59]. Ces deux restrictions sont séparées.')
h=data('entretien_plis').pivot(index='fold',columns='history',values='med_res')
out.append(table(['Résidu médian P12','Pli 1','Pli 2','Pli 3','Pli 4','Pli 5'],[[k+' · '+n,*h[k].tolist()] for k,n in [('non','662'),('oui','1 851'),('absent','1 281')]]))
p('Chez les particuliers négociables, 85/411 « non » atteignent 15 % de remise, contre 121/1 151 « oui ». Différence de 10,17 points de fréquence [5,87 à 14,53]. Après comparaison dans 56 strates communes d’année, de prix, de disponibilité des km et de photos, elle reste de 9,70 points sur 1 495 annonces. Les absences restent une modalité distincte.')
lim=data('plafond')
out.append(bars('Gain global maximal rétrospectif pour un décalage additif constant par groupe',['Entretien · 3 groupes','+ type vendeur · 6','+ tranche de photos · 18','+ km absent · 36'],[('3 794 négociables, prix fermes inchangés',lim.gain_oracle.values)],.021,5))
p('La médiane des résidus observés dans chaque groupe minimise exactement sa somme des écarts absolus après décalage constant, sans bornage. Ce calcul utilise les réponses réelles, jusque dans des groupes de 3 lignes. Il est donc volontairement optimiste. Même avec 18 groupes, le gain n’atteint que 0,00758 point. Cette borne ne concerne pas les autres formulations.')
close('Le résidu médian des « non » est positif dans les cinq plis. Le contraste moyen par paire peut refléter la composition du groupe. Il ne donne pas un gain de MAE. Le Ridge net utilise déjà l’entretien, ce qui peut mêler valeur du véhicule et comportement de négociation.','entretien entretien_plis contrastes standardisation intervalles plafond')
sec(2,'Les photos distinguent surtout les remises nulles')
x=data('photos')
out.append(bars('Professionnels négociables · fréquence selon les photos',['0–2 · 153','3–5 · 511','6–10 · 771'],[('Remise nulle',100*x.zero.values[:3]),('Remise ≥ 15 %',100*x.high.values[:3])],60,1,' %'))
p('Chez les professionnels, la hausse de fréquence du zéro entre les deux extrêmes est de <em>33,3 points [27,1 à 38,8]</em>. Celle des grandes remises vaut −2,2 points [−7,1 à 2,9]. Au-delà de 0,3 %, la médiane reste de 7,3, 7,4 et 7,6 points sur 99, 265 et 290 annonces.')
out.append(table(['Particuliers','n','Zéro','≥ 15 %','Médiane si > 0,3','n si > 0,3'],[[r.photos+' photos',r.n,pct(r.zero),pct(r.high),r.amount_med,r.amount_n] for r in x.iloc[3:].itertuples()]))
p('À tranches d’année, prix, présence de km et historique comparables, le contraste sur le zéro reste de 31,9 points chez les professionnels (864 annonces) et 12,0 chez les particuliers (1 504). Les poids de strate sont proportionnels à n₁n₂/(n₁+n₂). Seules les strates contenant les deux extrêmes sont retenues.')
close('Les photos semblent mieux distinguer la présence d’une concession que son montant une fois positive. La sélection sur Y > 0,3 peut modifier les groupes. Rien ne prouve qu’ajouter des photos réduirait la remise.','photos croisements standardisation fermes')
sec(3,'À véhicule comparable, la distance de prix compte')
p('1 396 paires d’annonces négociables à km connus et prix distincts, soit 1 490 annonces uniques. Chaque paire est orientée du véhicule le plus cher vers le moins cher. Un écart de log-prix de 0,1 correspond à +10,5 % et 0,2 à +22,1 %. Les égalités de remise ne comptent pas comme des succès.')
out.append(heat('Fréquence où la voiture la plus chère obtient une remise supérieure',data('paires'),['Plus chère, > 30 000 km de moins','Km proches (± 30 000)','Plus chère, > 30 000 km de plus'],['≤ 10,5 %','10,5–22,1 %','> 22,1 %'],'inc',1))
p('À kilométrages proches, la fréquence passe de 49,5 % [45,3 à 53,7] à <em>80,1 % [73,0 à 87,0]</em>. Dans ces 171 paires à grand écart, sur 81 modèles, la différence moyenne de remise atteint 5,98 points contre 4,47 prédits. L’écart résiduel moyen vaut 1,51 [0,62 à 2,42]. La fréquence reste à 75,6 % à type de vendeur identique (86 paires) et à 80,6 % dans le même pli (36 paires).')
p('Dans le test, 940 des 2 264 négociables ont au moins un comparable négociable du train de vendeur différent à km connus, dont 696 avec au plus 30 000 km d’écart. Ce décompte ne requiert pas d’écart de prix minimum.')
close('L’écart des remises moyennes est plus grand que celui des médianes prédites. Une partie peut venir de l’asymétrie des remises ou des versions. Les petits groupes de 9 à 26 paires sont très incertains.','paires paires_meme_type paires_meme_pli intervalles')
sec(4,'L’absence de kilométrage porte une information de prix')
out.append(bars('Prix plus faible du véhicule sans km dans une paire comparable',['Train · 644 paires','Test · 199 paires'],[('Toutes paires',[67.7,65.3]),('Même type de vendeur (339 et 105 paires)',[70.8,65.7])],100,1,' %'))
p('Le ratio médian des prix sans / avec km correspond à <em>−11,47 % dans le train et −11,40 % dans le test</em>. Les fréquences sur toutes paires ont pour IC [62,1 à 72,8] et [56,6 à 74,5] %. Ces groupes couvrent 331 annonces sans km du train et 138 du test. Sur 391 paires négociables du train, le contraste de remise résiduel vaut +0,47 [−0,49 à 1,53].')
x=data('ecart').query('old==True')
out.append(heat('Anciens négociables · fréquence des remises ≥ 15 % par écart logarithmique au prix net estimé',x,['Km connus','Km absents'],['≤ −0,15','−0,15 à 0','0 à 0,15','0,15 à 0,30','> 0,30'],'high',.6))
p('L’écart utilise le log-prix normalisé moins le log-prix net Ridge hors pli de P10 rang 0. Même lorsque cet écart est ≤ −0,15, 32/108 annonces sans km ont une remise forte contre 8/175 avec km. La médiane des résidus du premier groupe est néanmoins de −0,17 point.')
close('Une décote d’affichage associée au manque de km peut coexister avec de fortes remises. Une imputation du kilométrage ne reconstitue pas nécessairement cette décote. Les paires ne corrigent pas toutes les différences de finition ou d’état.','contrastes ecart profils')
sec(5,'L’identité du vendeur ne stabilise pas toutes ses caractéristiques')
x=data('vendeurs')
out.append(bars('Groupes vendeur–mois professionnels avec au moins deux annonces et des valeurs contradictoires',['Ancienneté','Volume déclaré','Téléphone vérifié','Ville'],[('Train · 377 groupes',100*(x.changed_groups/x.groups).values[:4]),('Test · 218 groupes',100*(x.changed_groups/x.groups).values[4:])],100,1,' %'))
p('L’ancienneté varie dans 374/377 groupes du train et 218/218 du test. L’amplitude médiane atteint 61 et 55 mois. Pourtant, le volume médian déclaré et le nombre de lignes du professionnel ont une corrélation de rang de 0,933 sur 129 vendeurs du train et 0,853 sur 130 du test.')
out.append(table(['Corrélation de Spearman avec la remise','Tous · 5 000','Professionnels · 2 043','Particuliers · 2 957'],[['Longueur de description','−0,220','−0,005','−0,016'],['Volume déclaré','−0,317','−0,029','−0,007'],['Nombre de photos','−0,293','−0,193','−0,132']]))
close('Le mois seul ne donne pas une chronologie complète. Saisie, anonymisation ou construction des données restent possibles. Le volume et la description distinguent surtout les types de vendeurs. Ne pas interpréter leur corrélation globale comme un effet individuel.','vendeurs resume.json')
sec(6,'La version est disponible, son identité est largement perdue')
p('Le prétraitement dense des arbres regroupe les modalités observées moins de dix fois. Aucune des 2 971 versions distinctes du train n’atteint ce seuil, même sur tout le train. Les versions déjà vues mais rares partagent donc une colonne, et les inédites sont ignorées. La branche Ridge de décote n’utilise pas la version. Les auxiliaires de prix peuvent encore en exploiter une partie.')
v=data('visibilite').query("table=='test' and champ in ['version','modelkey','color']")
out.append(bars('Test · catégories parmi les valeurs renseignées, fréquence calculée sur les 5 000 lignes du train',['Version · 1 952','Marque et modèle · 3 000','Couleur · 2 296'],[(label,100*(v[col]/v.n).values) for label,col in [('Inédites','inconnu'),('Vues 1 à 9 fois','rare'),('Vues ≥ 10 fois','frequent')]],100,1,' %'))
p('Sur les négociables, la MAE passe de 2,96 à 3,06 quand la version manque à km connu (2 081 et 1 079 lignes), et de 5,93 à 6,62 à km absent (418 et 216). La longueur du titre ne paraît pas résumer celle de la version, avec ρ = −0,006 sur 3 332 lignes du train et −0,018 sur 1 952 lignes du test.')
p('Autre choix de transformation, l’âge est calculé comme 2026 − année. Ajouter une constante conserve les rangs, mais modifie km/âge. La dernière année observée est 2018. Sans année certaine de publication, ce ratio n’est pas une mesure vérifiée de l’usage annuel. La branche Ridge emploie séparément l’année et le kilométrage.')
close('La compression des catégories est vérifiable. Elle ne démontre pas un gain possible. P4 a déjà écarté les termes génériques de version. Les effectifs du graphique portent sur tout le train et surestiment la couverture possible dans un pli.','visibilite version profil')
sec(7,'Des grilles et des options structurées, sans preuve de gain')
p('Les 8 000 prix normalisés et les 6 435 kilométrages positifs sont des multiples de 500. Les kilométrages nuls sont isolés (184 et 103). Sur les dix restes modulo 5 000, les tests descriptifs d’uniformité du χ² donnent p = 0,062 et 0,447 pour les prix, 0,077 et 0,105 pour les km positifs, train puis test. Une préférence supplémentaire pour une terminaison n’est pas établie. Les observations d’un vendeur peuvent dépendre entre elles.')
out.append(bars('Après exclusion des 1 787 zéros et des 542 valeurs à 0,3 % · reste de la remise en dixièmes modulo 3',['Reste 0','Reste 1','Reste 2'],[('Effectifs sur 2 671 remises',[894,891,886])],1000,0))
p('Parmi les 2 312 lignes du train avec une ou deux options, seules 27 cochent une des sept dernières colonnes d’options dans l’ordre du CSV. C’est le cas de 2 410/2 688 au-delà de deux options. Le test reproduit ce contraste (23/1 356 et 1 469/1 644). Une part est mécanique, car plus de cases cochées accroît la probabilité d’en toucher une parmi sept.')
out.append(bars('Options · part des remises ≥ 15 % sur les négociables',['1 ou 2 · 1 735','3 ou plus · 2 059'],[('Fréquence',[12.16,11.85])],15,2,' %'))
p('La cylindrée normalisée et la puissance fiscale sont elles aussi très liées (ρ = 0,930 et 0,934). À l’inverse, les absences des sept champs km, version, couleur, entretien, carrosserie, sièges et portes sont peu corrélées deux à deux, avec |ρ de Pearson| maximal de 0,028 puis 0,048.')
close('Les chiffres sont compatibles avec un mélange de zéros, de petites concessions regroupées et de valeurs au dixième. Ils ne prouvent ni la cause ni la règle génératrice. Une structure spectaculaire dans les options ne se retrouve pas dans la fréquence brute des fortes remises.','grilles options resume.json')
sec(8,'Les erreurs dépassant dix points pèsent 37,3 % de la perte')
x=data('difficulte')
out.append(bars('Répartition des annonces et de la perte absolue par erreur de P12',['≤ 1 · 2 238',']1, 5] · 1 659',']5, 10] · 711','> 10 · 392'],[('Annonces',100*x.n.values/5000),('Perte',100*x.loss_sum.values/x.loss_sum.sum())],50,1,' %'))
p('Parmi les 392 cas difficiles, 70,2 % sont anciens et 44,6 % sans km, contre 30,9 % et 10,2 % pour les 2 238 cas faciles. Les sous-estimations représentent 80,1 % des grandes erreurs. Les 110 prix fermes dans cette queue sont tous sous-estimés par construction. Parmi les 282 négociables restants, 141 sont sans km et 61 ont obtenu au plus 0,3 %. Augmenter toutes les prédictions aggraverait certaines erreurs.')
out.append(table(['Négociables','n','MAE','Erreur > 10','Part de la perte totale'],[[('Ancien' if r.old else 'Récent')+(' sans km' if r.miss else ' avec km'),r.n,r.mae,pct(r.hard),pct(r.loss_sum/x.loss_sum.sum())] for r in data('charge').query('price_firm==0').itertuples()]))
close('Les anciens sans km sont les plus difficiles par annonce. Les 2 210 récents avec km représentent néanmoins 34,7 % de la perte globale par leur volume. Ces groupes définis par l’erreur sont rétrospectifs.','difficulte difficulte_neg charge')
sec(9,'Les messages révèlent une distinction indisponible au test')
p('Diagnostic du train uniquement. Le nombre de messages est absent sur 514 lignes d’apprentissage et sur les 3 000 lignes du test. Pour réduire l’effet de la prévision de départ, regardons les 633 annonces négociables dont P12 prédit plus de 8 et au plus 12 points.')
x=data('messages').query("zone=='8–12'")
out.append(bars('Même bande de prévision · médianes en points',['0–3 messages · 128','4–8 · 216','9–20 · 159','> 20 · 55','Non renseigné · 75'],[('Remise observée',x.y.values),('Prévision P12',x.pred.values)],24,2))
p('Sur tout le train avec compteur renseigné, 253 des 255 annonces à plus de 20 messages ont une remise ≥ 15 %, contre 2 sur 2 446 à trois messages ou moins. Dans la bande du graphique, les extrêmes donnent 55/55 et 0/128. La prédiction ne distingue pas cette amplitude.')
close('Le compteur peut être une conséquence de la négociation ou partager un mécanisme de génération avec elle. Cette association ne quantifie pas une erreur irréductible. Aucun calcul prédictif n’utilise les messages. Les tentatives antérieures de proxy et de distillation sont exclues des prochaines pistes.','messages messages_global')
sec(10,'Les deux premiers plis sont un filtre fragile')
g=data('decoupage')
out.append(table(['Gain contre S5','Plis 1–2 · 2 000','Plis 3–5 · 3 000','Total · 5 000'],[[k,fr(g[k][:2].mean(),5),fr(g[k][2:].mean(),5),fr(g[k].mean(),5)] for k in ['P9','P10','P12']]))
out.append(bars('Gain signé de P12 face à S5 · 1 000 annonces par pli',['Pli '+str(i) for i in range(1,6)],[('Gain en MAE',g.P12.values)],.07,4))
p('P9 et P10 inversent leur gain entre le premier écran et les trois plis suivants. P12 garde un gain positif, mais le gain moyen des deux premiers plis dépasse deux fois celui des trois suivants. Comparaison descriptive sur la même graine 947123. P13-bis a convergé puis perdu 0,474 point au seul premier pli. Les trois variantes P14 perdent au moins 0,48 point sur les deux premiers. P15 s’abstient sur les cinq plis. Ces échecs ont des significations distinctes.')
p('Les erreurs hors pli protègent chaque prédiction individuelle de sa propre cible si le calcul est correctement imbriqué. Elles ne protègent pas les décisions de recherche successives contre l’adaptation aux mêmes étiquettes. Les OOF des autres plis peuvent aussi dépendre d’un exemple en cours d’évaluation. En particulier, ne jamais construire les futurs comparables supervisés à partir des OOF globales pour estimer un gain externe.')
close('Impossible de mesurer exactement l’optimisme sans observations indépendantes. Préenregistrer critères, groupes et signe attendu, évaluer les cinq plis sans choisir le meilleur découpage, réserver les partitions protégées après gel. Un nouveau découpage réutilise les mêmes cibles.','decoupage')
sec(11,'Trois pistes à départager après accord')
p('<em>1 · Séparer l’entretien déclaré du prix de référence.</em> Potentiel prioritaire. À entrées constantes pour la remise, retirer uniquement service_history de la valorisation nette S5 et S6, puis comparer à une branche témoin qui le conserve. Mesurer le contraste résiduel « non − oui » et la MAE par type de vendeur. Ce test de rôle diffère de l’ajout de variables de complétude de P6. Le résultat attendu est un contraste résiduel plus faible sans perte globale. Un biais moyen réduit sans gain de MAE ne suffit pas.')
p('<em>2 · Mesurer la sensibilité au prix par différences entre véhicules appariés.</em> Utiliser les paires techniques du seul apprentissage interne pour estimer la variation de remise associée au différentiel de log-prix selon le différentiel de km. Pondérer pour limiter la répétition des mêmes annonces. Ancrer le niveau absolu par les observations individuelles. Évaluer la calibration du contraste sur paires du même pli et la MAE de toutes les lignes. P7 agrégeait des niveaux de remise de voisins. Cette piste cible une variation, sans modifier directement les annonces en fonction du résultat de leur paire.')
p('<em>3 · Décote d’affichage associée à l’absence de km.</em> Mesurer, dans chaque sous-pli de train, le décalage de log-prix à configuration comparable entre km présents et absents. Le décomposer par cohorte avec repli vers le décalage global si les groupes sont petits. Séparer cet effet de l’écart utilisé pour évaluer la marge. Comparer à une variante placebo avec permutation du statut au sein des cohortes. Aucune reconstruction de km comme en P4 ou P11. Rejeter si le gain ne résiste pas chez les vraies absences ou dégrade les km connus.')
p('Pour chacune, figer une seule variante et un témoin. Comparer hors pli à P12, avec IC appariés par vendeur et contrôle par modèle. Un gain global de 0,03 sur au moins quatre plis favorables sur cinq constitue le seuil proposé pour poursuivre. Enregistrer également toutes les pertes. Aucune de ces pistes n’a été entraînée.')
close('Aucune observation du présent audit ne justifie de modifier la soumission en réserve. Le premier test est le plus simple à interpréter. Les deux autres restent exploratoires.','audit.py resume.json')
out.append('<footer class="note">NHXDS · P16 · Rapport autonome, tableaux CSV dans le dossier de l’audit. Les graphiques sont intégrés et ne nécessitent aucune connexion.</footer></html>')
(D/'P16.html').write_text('\n'.join(out),encoding='utf8')
print(len(out),len(''.join(out)))
