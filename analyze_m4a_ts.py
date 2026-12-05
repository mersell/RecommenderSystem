"""timestamp dosyasi: 252,984,396 olay satiri. Bellege sigmasi icin (user,track) ciftlerine
agirlikli (olay sayisi) toplanir; tum istatistikler olay satiri uzerinden hesaplanir."""
import json, sys
import numpy as np, pandas as pd

path = 'data/music4all_onion/userid_trackid_timestamp.tsv.bz2'
SH = 20  # track kodu < 2**20
tracks = pd.Index([], dtype=object)
K, W = [], []
nrows = 0
tmin = tmax = None
bad = 0
for ch in pd.read_csv(path, sep='\t', chunksize=5_000_000,
                      dtype={'user_id': np.int64, 'track_id': str, 'timestamp': str}):
    t = pd.to_datetime(ch['timestamp'], errors='coerce')
    bad += int(t.isna().sum())
    mn, mx = t.min(), t.max()
    tmin = mn if tmin is None else min(tmin, mn)
    tmax = mx if tmax is None else max(tmax, mx)
    codes = tracks.get_indexer(ch['track_id'])
    miss = codes < 0
    if miss.any():
        tracks = tracks.append(pd.Index(ch['track_id'][miss].unique()))
        codes = tracks.get_indexer(ch['track_id'])
    key = (ch['user_id'].to_numpy() << SH) | codes.astype(np.int64)
    k, w = np.unique(key, return_counts=True)
    K.append(k); W.append(w.astype(np.int64))
    nrows += len(ch); print('rows', nrows, file=sys.stderr, flush=True)
assert len(tracks) < 2 ** SH
key = np.concatenate(K); w = np.concatenate(W); del K, W
order = np.argsort(key, kind='stable'); key = key[order]; w = w[order]; del order
first = np.r_[True, key[1:] != key[:-1]]
idx = np.flatnonzero(first)
w = np.add.reduceat(w, idx); key = key[idx]; del idx, first
uid = key >> SH
item = (key & ((1 << SH) - 1)).astype(np.int64)
_, u = np.unique(uid, return_inverse=True)
u = u.astype(np.int64); i = item; del uid, key, item


def desc(a):
    return dict(min=int(a.min()), median=float(np.median(a)), mean=float(a.mean()), max=int(a.max()))


nu, ni = u.max() + 1, i.max() + 1
uc = np.bincount(u, weights=w, minlength=nu).astype(np.int64)
ic = np.bincount(i, weights=w, minlength=ni).astype(np.int64)
uc = uc[uc > 0]; ic = ic[ic > 0]
res = {'time_min': str(tmin), 'time_max': str(tmax), 'unparseable_timestamps': bad,
       'rows_events': int(w.sum()), 'unique_user_track_pairs': int(len(w)),
       'basic': dict(users=len(uc), items=len(ic), rows=int(w.sum()),
                     density=float(w.sum() / (len(uc) * len(ic))),
                     per_user=desc(uc), per_item=desc(ic))}
kc = []
for k in (3, 5, 10):
    mask = np.ones(len(u), bool)
    while True:
        a = np.bincount(u[mask], weights=w[mask], minlength=nu)
        b = np.bincount(i[mask], weights=w[mask], minlength=ni)
        new = mask & (a[u] >= k) & (b[i] >= k)
        if new.sum() == mask.sum():
            break
        mask = new
    kc.append(dict(k=k, users=int(np.unique(u[mask]).size), items=int(np.unique(i[mask]).size),
                   rows=int(w[mask].sum()), unique_pairs=int(mask.sum())))
res['kcore'] = kc
pd.Series(tracks).to_csv('m4a_tracks_in_ts.csv', index=False, header=['track_id'])
json.dump(res, open('results_m4a_ts.json', 'w'), indent=1)
print(json.dumps(res, indent=1))
