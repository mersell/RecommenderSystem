import json, sys
import numpy as np, pandas as pd
from analysis_common import basic_stats, kcore, unique_pairs

path = 'data/music4all_onion/userid_trackid_count.tsv.bz2'
tracks = pd.Index([], dtype=object)
U, I, C = [], [], []
nrows = 0
for ch in pd.read_csv(path, sep='\t', chunksize=5_000_000,
                      dtype={'user_id': np.int64, 'track_id': str, 'count': np.int64}):
    codes = tracks.get_indexer(ch['track_id'])
    miss = codes < 0
    if miss.any():
        new = pd.Index(ch['track_id'][miss].unique())
        tracks = tracks.append(new)
        codes = tracks.get_indexer(ch['track_id'])
    U.append(ch['user_id'].to_numpy()); I.append(codes.astype(np.int32)); C.append(ch['count'].to_numpy().astype(np.int32))
    nrows += len(ch); print('rows', nrows, file=sys.stderr, flush=True)
u = np.concatenate(U); i = np.concatenate(I); c = np.concatenate(C)
del U, I, C
_, u = np.unique(u, return_inverse=True)
u = u.astype(np.int64); i = i.astype(np.int64)
res = {'basic': basic_stats(u, i), 'unique_pairs': unique_pairs(u, i),
       'sum_play_counts': int(c.sum()), 'count_min': int(c.min()), 'count_median': float(np.median(c)),
       'count_mean': float(c.mean()), 'count_max': int(c.max())}
res['kcore'] = [kcore(u, i, k) for k in (3, 5, 10)]
pd.Series(tracks).to_csv('m4a_tracks_in_count.csv', index=False, header=['track_id'])
json.dump(res, open('results_m4a_count.json', 'w'), indent=1)
print(json.dumps(res, indent=1))
