"""Courbes partielles P36, sans entraînement. Bande = étendue des cinq plis."""
from pathlib import Path
import numpy as np
import pandas as pd

out=Path(__file__).resolve().parent
d=pd.read_csv(out/'curves.csv')
colors=['#1767a6','#bb4c27','#467344']
svg=['<svg xmlns="http://www.w3.org/2000/svg" width="900" height="420" viewBox="0 0 900 420">',
     '<rect width="900" height="420" fill="white"/>',
     '<g font-family="Arial,sans-serif" font-size="12" fill="#222">',
     '<text x="20" y="22" font-size="16">P36 · Effets partiels, particulier, entretien oui</text>']
for panel,feature in enumerate(('A','D')):
    subset=d[(d.feature==feature)&(d.dealer==0)&(d.service=='oui')&(d.log_gap.abs()<=.3)]
    x0=65+panel*440; y0=65; width=365; height=265
    vals=subset.effect_vs_zero
    bound=max(abs(vals.min()),abs(vals.max()),.1)*1.1
    def xy(x,y): return x0+(x+.3)/.6*width,y0+height/2-y/bound*height/2
    def points(xs,ys): return ' '.join(f'{xy(x,y)[0]:.1f},{xy(x,y)[1]:.1f}' for x,y in zip(xs,ys))
    svg.append(f'<text x="{x0}" y="48">{feature} · écart logarithmique</text>')
    for x in [-.3,-.2,0,.2,.3]:
        px,_=xy(x,0)
        svg.append(f'<text x="{px:.1f}" y="{y0+height+17}" text-anchor="middle">{x:g}</text>')
    for y in [-bound,0,bound]:
        _,py=xy(0,y)
        svg.append(f'<path d="M{x0},{py:.1f} h{width}" stroke="#ddd" fill="none"/>')
        svg.append(f'<text x="{x0-5}" y="{py+4:.1f}" text-anchor="end">{y:.1f}</text>')
    for i,(mode,missing,label) in enumerate([('full',0,'km connu'),('full',1,'km absent'),('base',0,'sans interactions')]):
        v=subset[(subset.model==mode)&(subset.km_missing==missing)].pivot(index='log_gap',columns='fold',values='effect_vs_zero').sort_index()
        x=v.index.to_numpy(); lo=v.min(axis=1).to_numpy(); hi=v.max(axis=1).to_numpy()
        svg.append(f'<polygon points="{points(np.r_[x,x[::-1]],np.r_[lo,hi[::-1]])}" fill="{colors[i]}" opacity=".12"/>')
        svg.append(f'<polyline points="{points(x,v.mean(axis=1))}" stroke="{colors[i]}" stroke-width="2" fill="none"/>')
        svg.append(f'<text x="{x0+i*115}" y="373" fill="{colors[i]}">{label}</text>')
svg.extend(['<text x="20" y="405">Effet en points par rapport à un écart nul. Bande = minimum et maximum des plis.</text>','</g></svg>'])
(out/'curves.svg').write_text('\n'.join(svg),encoding='utf-8')
