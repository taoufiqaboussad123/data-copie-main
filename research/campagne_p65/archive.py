"""Export descriptive segment tables and index local campaign summaries."""
from pathlib import Path
import json, re
import pandas as pd

OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[1]

def main():
    r=json.loads((OUT/'results.json').read_text(encoding='utf8'))
    pd.DataFrame([dict(family=k,**row) for k,rows in r['segments'].items() for row in rows]).to_csv(
        OUT/'segments.csv',index=False,float_format='%.8f')
    dirs=[p for p in (ROOT/'research').iterdir() if p.is_dir() and p.name.startswith('campagne_')]
    index=[]
    for n in range(65):
        if n<=3: matches=[ROOT/'research/campagne_01']
        else:
            matches=[p for p in dirs if re.match(rf'campagne_p{n}(?!\d)',p.name)]
        docs=[]
        for p in sorted(matches):
            for name in ['BILAN.md','SYNTHESE.md','CLOTURE.md','PLAN.md','PROTOCOLE.md']:
                f=p/name
                if f.exists(): docs.append(f.relative_to(ROOT).as_posix())
        index.append(dict(campaign=f'P{n}',documents=docs,
            note='' if docs else 'Aucun résumé autonome identifié dans un dossier portant ce numéro.'))
    (OUT/'index_historique.json').write_text(json.dumps(index,indent=2,ensure_ascii=False),encoding='utf8')

if __name__=='__main__': main()
