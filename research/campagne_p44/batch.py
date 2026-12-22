"""Reprend les plis manquants de P44, dans un seul processus limité."""
from .run import OUT, run

for seed in (8173, 9029):
    for fold in range(1, 6):
        if not (OUT / f'fold_{seed}_{fold}.npz').exists():
            run(seed, fold)
