"""Fixed, auditable extraction from official version strings. No fitted dictionary."""
import re
import numpy as np
import pandas as pd

ENGINE=re.compile(r'(?<![\d.,])([0-6][.,]\d{1,2})(?!\d)(?!\s*kwh)',re.I)
DOOR=re.compile(r'(?<![\d.])([23456])d\b',re.I)
POWER=re.compile(r'(?<!\d)(\d{2,3})\s*(bhp|hp|ps)\b',re.I)
MOTOR=re.compile(r'(?<![a-z])(diesel|tdci|tdi|dci|hdi|cdi|petrol|gasoline|tsi|tfsi|gdi|mpi)(?![a-z])',re.I)
GEAR=re.compile(r'(?<![a-z])(auto|automatic|dsg|pdk|powershift|tronic|cvt|dct|egs|manual)(?![a-z])',re.I)
DIESEL={'diesel','tdci','tdi','dci','hdi','cdi'}
PETROL={'petrol','gasoline','tsi','tfsi','gdi','mpi'}

def unique(xs): return sorted(set(xs))
def single(xs): return xs[0] if len(xs)==1 else np.nan
def state(values, structured, kind):
    if len(values)==0: return 'absent'
    if len(values)!=1 or pd.isna(structured): return 'ambiguous'
    a=values[0]
    if kind=='engine': return 'coherent' if abs(a-structured)<=.15 else 'divergent'
    if kind=='fuel' and structured not in ('Diesel','Petrol'): return 'ambiguous'
    if kind=='gear' and structured not in ('Automatic','Manual'): return 'ambiguous'
    return 'coherent' if a==structured else 'divergent'

def extract(d):
    rows=[]
    for r in d.itertuples(index=False):
        v='' if pd.isna(r.version) else str(r.version).lower()
        ev=unique(float(x.replace(',','.')) for x in ENGINE.findall(v) if .6<=float(x.replace(',','.'))<=6.5)
        dv=unique(int(x) for x in DOOR.findall(v))
        pv=unique((int(n),u) for n,u in POWER.findall(v) if 40<=int(n)<=700)
        mv=unique(MOTOR.findall(v)); fv=unique('Diesel' if x in DIESEL else 'Petrol' for x in mv if x in DIESEL|PETROL)
        gv=unique('Manual' if x=='manual' else 'Automatic' for x in GEAR.findall(v))
        eng=r.engine_l/1000 if pd.notna(r.engine_l) and r.engine_l>10 else r.engine_l
        states=[state(ev,eng,'engine'),state(dv,r.doors,'door'),state(fv,r.fuel,'fuel'),state(gv,r.gearbox,'gear')]
        row=dict(txt_engine=single(ev),txt_doors=single(dv),txt_power=pv[0][0] if len(pv)==1 else np.nan,
                 txt_power_unit=pv[0][1] if len(pv)==1 else '__unknown__',
                 txt_motor=mv[0] if len(mv)==1 else '__unknown__',
                 txt_fuel=fv[0] if len(fv)==1 else '__unknown__',
                 txt_gear=gv[0] if len(gv)==1 else '__unknown__')
        for key,values,s in zip(('engine','doors','fuel','gear'),(ev,dv,fv,gv),states):
            row['extract_'+key]=('absent' if not values else 'unique' if len(values)==1 else 'ambiguous')
            row['state_'+key]=s
        row['extract_power']='absent' if not pv else 'unique' if len(pv)==1 else 'ambiguous'
        row['extract_motor']='absent' if not mv else 'unique' if len(mv)==1 else 'ambiguous'
        rows.append(row)
    return pd.DataFrame(rows,index=d.index)

TECH=['txt_engine','txt_doors','txt_power','txt_power_unit','txt_motor','txt_fuel','txt_gear',
      'extract_engine','extract_doors','extract_fuel','extract_gear','extract_power','extract_motor']
COH=['state_engine','state_doors','state_fuel','state_gear']
