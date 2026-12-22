"""P40 : diagnostic descriptif, sans ajustement de modèle."""
from collections import Counter
from pathlib import Path
import hashlib
import json
import re
import time
import unicodedata

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def norm(value):
    if pd.isna(value):
        return ''
    return ' '.join(unicodedata.normalize('NFKC', str(value)).casefold().split())


def words(value):
    return re.findall(r'[^\W_]+', value, flags=re.UNICODE)


def features(row):
    v = norm(row.version)
    if not v:
        return [set(), set(), set()]
    boiler = set(words(norm(row.make)) + words(norm(row.model)))
    stripped = ' '.join(w for w in words(v) if w not in boiler)
    return [{v}, set(words(stripped)),
            {stripped[i:i+3] for i in range(len(stripped)-2)}]


def coverage(train, query, fs):
    out = {}
    for j, name in enumerate(('exact', 'words_no_make_model', 'char3_no_make_model')):
        counts = Counter(t for i in train for t in fs[i][j])
        rows = [fs[i][j] for i in query]
        nonempty = [r for r in rows if r]
        out[name] = dict(nonempty=len(nonempty), vocabulary=len(counts))
        for threshold in (1, 5, 10):
            out[name][str(threshold)] = dict(
                any_count=sum(any(counts[t] >= threshold for t in r) for r in nonempty),
                mean_fraction=float(np.mean([sum(counts[t] >= threshold for t in r)/len(r)
                                              for r in nonempty])) if nonempty else None)
    return out


def compact_chars(train, query, fs):
    counts = Counter(t for i in train for t in fs[i][2])
    vocab = {t for t, _ in sorted(counts.items(), key=lambda x: (-x[1], x[0]))[:64]}
    patterns = [frozenset(fs[i][2] & vocab) for i in query if fs[i][0]]
    return dict(vocabulary=len(vocab), rows=len(patterns),
                nonempty=sum(bool(p) for p in patterns),
                distinct_patterns=len(set(patterns)),
                mean_active=float(np.mean([len(p) for p in patterns])))


def main():
    start = time.perf_counter()
    read = lambda path: pd.read_csv(path, usecols=lambda c: c != 'n_messages')
    d, test = read(ROOT/'data/train.csv'), read(ROOT/'data/test.csv')
    with np.load(ROOT/'research/campagne_p31/oof_aligned.npz', allow_pickle=False) as z:
        fold, s9, idx = z['fold'], z['s9'], z['idx']
    assert np.array_equal(idx, np.arange(len(d))) and d.id.is_unique
    expected = np.empty(len(d), dtype=int)
    for f, iv in enumerate(np.array_split(np.random.RandomState(220319).permutation(len(d)), 5), 1):
        expected[iv] = f
    assert np.array_equal(fold, expected)
    y = d.discount.to_numpy(float)
    assert np.isfinite(s9).all()
    allrows = pd.concat([d, test], ignore_index=True)
    fs = [features(row) for row in allrows[['version','make','model']].itertuples(index=False)]
    versions = allrows.version.map(norm).to_numpy()
    n = len(d)
    per_fold = []
    seen = np.zeros(n, dtype=bool)
    common = np.zeros(n, dtype=bool)
    for f in range(1, 6):
        tr, va = np.flatnonzero(fold != f), np.flatnonzero(fold == f)
        counts = Counter(versions[i] for i in tr if versions[i])
        seen[va] = [bool(versions[i]) and counts[versions[i]] > 0 for i in va]
        common[va] = [bool(versions[i]) and counts[versions[i]] >= 5 for i in va]
        per_fold.append(dict(fold=f, coverage=coverage(tr, va, fs),
                             compact_chars=compact_chars(tr, va, fs)))
    present = versions[:n] != ''
    loss = abs(y-s9)
    groups = {'absent': ~present, 'present_unseen': present & ~seen,
              'present_seen_1_to_4': seen & ~common, 'present_seen_5plus': common}
    stats = {k: dict(n=int(m.sum()), mae=float(loss[m].mean()) if m.any() else None,
                     share_total_loss=float(loss[m].sum()/loss.sum())) for k,m in groups.items()}
    counts = Counter(versions[i] for i in range(n) if versions[i])
    result = dict(train_n=n, test_n=len(test), train_present=int(present.sum()),
        train_unique=int(len(counts)), train_singletons=int(sum(v == 1 for v in counts.values())),
        test_present=int(sum(bool(v) for v in versions[n:])),
        test_exact_seen=int(sum(bool(v) and v in counts for v in versions[n:])),
        oof_exact_seen=int(seen.sum()), oof_exact_seen_5plus=int(common.sum()),
        s9_mae=float(loss.mean()), groups=stats, folds=per_fold,
        test_coverage=coverage(range(n), range(n,len(allrows)), fs),
        test_compact_chars=compact_chars(range(n), range(n,len(allrows)), fs),
        sha256={str(p):sha(ROOT/p) for p in ('data/train.csv','data/test.csv',
                 'research/campagne_p31/oof_aligned.npz')}, seconds=time.perf_counter()-start)
    (OUT/'diagnostic.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({k:result[k] for k in ('train_n','train_present','train_unique','train_singletons',
          'test_present','test_exact_seen','oof_exact_seen','oof_exact_seen_5plus','s9_mae','groups','seconds')}, indent=2))


if __name__ == '__main__':
    main()
