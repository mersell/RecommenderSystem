"""splits_v2 uzerinde: (a) trainval ve test_final icin tekil (user,item) cifti, density, sparsity
(b) train (k=5 sonrasi) uzerinde long-tail (rank - etkilesim sayisi, log-log) grafikleri.
Cikti: results_v2_density.json, figures/longtail_*.png"""
import json, os
import numpy as np, pandas as pd
import pyarrow as pa, pyarrow.parquet as pq
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

DS = [('music4all_onion', 'music4all', 'Music4All-Onion'), ('lfm_beyms', 'lfmbeyms', 'LFM-BeyMS'), ('yambda', 'yambda', 'Yambda-50M')]


def batches(path, cols):
    """(user dizisi veya None, item kod dizisi) verir; item kodlari dosya boyunca tutarlidir."""
    items = None
    for b in pq.ParquetFile(path).iter_batches(batch_size=2_000_000, columns=cols):
        a = b.column(b.schema.get_field_index('item_id'))
        if pa.types.is_dictionary(a.type) or pa.types.is_string(a.type):
            if not pa.types.is_dictionary(a.type):
                a = a.dictionary_encode()
            d = pd.Index(a.dictionary.to_pylist())
            if items is None:
                items = pd.Index([], dtype=object)
            new = d[items.get_indexer(d) < 0]
            items = items.append(new)
            code = items.get_indexer(d)[a.indices.to_numpy()]
        else:
            code = a.to_numpy()
        u = b.column(b.schema.get_field_index('user_id')).to_numpy() if 'user_id' in cols else None
        yield u, code.astype(np.int64)


def density(path):
    keys, rows = [], 0
    for u, i in batches(path, ['user_id', 'item_id']):
        assert u.max() < 2 ** 31 and i.max() < 2 ** 32
        keys.append(np.unique((u.astype(np.int64) << 32) | i))
        rows += len(i)
    k = np.unique(np.concatenate(keys))
    nu = len(np.unique(k >> 32)); ni = len(np.unique(k & 0xFFFFFFFF))
    d = len(k) / (nu * ni)
    return dict(rows=rows, users=nu, items=ni, unique_pairs=len(k), density_pct=100 * d, sparsity_pct=100 * (1 - d))


def item_counts(path):
    c = pd.Series(dtype=np.int64)
    for _, i in batches(path, ['item_id']):
        v, n = np.unique(i, return_counts=True)
        c = c.add(pd.Series(n, index=v), fill_value=0)
    return np.sort(c.to_numpy().astype(np.int64))[::-1]


res, curves = {}, {}
os.makedirs('figures', exist_ok=True)
for ds, short, title in DS:
    res[ds] = {k: density(f'splits_v2/{k}_{ds}.parquet') for k in ('trainval', 'test_final')}
    print(ds, res[ds], flush=True)
    c = item_counts(f'splits_v2/train_{ds}.parquet')
    curves[title] = c
    res[ds]['train_longtail'] = dict(items=len(c), rows=int(c.sum()), min=int(c.min()), median=float(np.median(c)),
                                     mean=float(c.mean()), max=int(c.max()),
                                     top1pct_items_share=float(c[:max(1, len(c) // 100)].sum() / c.sum()),
                                     top10pct_items_share=float(c[:max(1, len(c) // 10)].sum() / c.sum()))
    print(ds, res[ds]['train_longtail'], flush=True)
    fig, ax = plt.subplots(figsize=(5, 3.5))
    ax.loglog(np.arange(1, len(c) + 1), c, lw=1.8)
    ax.set_xlabel('Item popularity rank'); ax.set_ylabel('Interactions in train')
    ax.set_title(f'{title}: item long tail (train, k=5)')
    ax.grid(True, which='major', alpha=0.3)
    fig.tight_layout(); fig.savefig(f'figures/longtail_{short}.png', dpi=300); plt.close(fig)

fig, ax = plt.subplots(figsize=(5, 3.5))
for (title, c), ls in zip(curves.items(), ('-', '--', ':')):
    ax.loglog(np.arange(1, len(c) + 1), c, ls, lw=1.8, label=title)
ax.set_xlabel('Item popularity rank'); ax.set_ylabel('Interactions in train')
ax.set_title('Item long tail (train, k=5)'); ax.grid(True, which='major', alpha=0.3); ax.legend()
fig.tight_layout(); fig.savefig('figures/longtail_comparison.png', dpi=300); plt.close(fig)
json.dump(res, open('results_v2_density.json', 'w'), indent=1)
