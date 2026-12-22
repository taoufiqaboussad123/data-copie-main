"""Planche statistique réalisée sur les tableaux agrégés P16."""
from pathlib import Path
import os
D=Path(__file__).resolve().parent
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'text.color':'#163749','axes.labelcolor':'#163749','xtick.color':'#46606e','ytick.color':'#163749'})
def get(s):return pd.read_csv(D/(s+'.csv'))
navy='#163749';blue='#147d79';amber='#c65b2d'
fig,axes=plt.subplots(2,2,figsize=(14,9.5))
fig.patch.set_facecolor('#f6f8f6')
fig.subplots_adjust(top=.746,left=.109,right=.959,bottom=.135,wspace=.39,hspace=.68)
fig.text(.049,.951,'NHXDS     /     P16                                      AUDIT DES DONNÉES OFFICIELLES',fontsize=11,weight='bold',color=blue)
fig.text(.047,.895,'Où P12 perd-il des points de remise ?',fontsize=25,weight='bold')
fig.text(.049,.854,'5 000 annonces évaluées hors pli     •     3 794 négociables     •     MAE de référence  3,15903',fontsize=13)
def bars(ax,title,labels,values,names,limit,unit,digits=1):
 ax.set_facecolor('#f6f8f6')
 ax.set_title(title,loc='left',fontsize=13,pad=31,fontweight='bold')
 ax.set_xlim(0,limit); ax.set_yticks(np.arange(len(labels)),labels,fontsize=10)
 ax.invert_yaxis()
 ax.set_xticks([])
 ax.tick_params(axis='y',length=0,pad=7)
 for edge in ax.spines.values():edge.set_visible(False)
 for i,v in enumerate(values):
  bar=ax.barh(np.arange(len(labels))+(i-.5)*.35,v,height=.29,color=[blue,amber][i],label=names[i])
  ax.bar_label(bar,labels=[f'{w:.{digits}f}'.replace('.',',')+unit for w in v],padding=5,fontsize=10)
 ax.legend(ncol=2,loc='lower left',bbox_to_anchor=(0,1),frameon=False,borderaxespad=0,handlelength=1.1,fontsize=10)
x=get('contrastes').query("table=='train' and contraste=='entretien' and restriction in ['nego','strict','meme_pli']")
bars(axes[0,0],'01   Écart de remise, entretien « non » − « oui »',['289 paires','78 paires¹','54 paires²'],[x.y,x.p12],['Observé','Prédit par P12'],5.2,' pt',2)
x=get('paires').query("km_group=='proche'")
bars(axes[0,1],'02   Écart de remise, cher − moins cher',['≤ 10,5 %\nn = 529','10,5 à 22 %\nn = 300','> 22 %\nn = 171'],[x.obs,x.p12],['Observé','Prédit par P12'],7.8,' pt',2)
x=get('photos').iloc[:3]
bars(axes[1,0],'03   Professionnels négociables et photos',['0 à 2\nn = 153','3 à 5\nn = 511','6 à 10\nn = 771'],[100*x.zero,100*x.high],['Remise nulle','Remise ≥ 15 %'],65,' %')
x=get('difficulte')
bars(axes[1,1],'04   Poids des erreurs absolues de P12',['≤ 1 pt','1 à 5 pts','5 à 10 pts','> 10 pts'],[x.n/50,100*x.loss_sum/x.loss_sum.sum()],['Part des annonces','Part de la perte'],58,' %')
fig.text(.049,.066,'¹ Même type de vendeur et kilométrages distants de 30 000 km au plus.   ² Même pli de validation.   02 : classes de prix relatifs à km proches.',fontsize=10)
fig.text(.049,.034,'Les paires partagent marque, modèle, année, cylindrée, carburant et boîte. Les écarts moyens observés ne mesurent pas un gain de MAE.',fontsize=10,color='#46606e')
fig.savefig(D/'synthese.png',dpi=128)
