import json
import numpy as np, pandas as pd
from analysis_common import basic_stats, kcore, unique_pairs

B = 'data/lfm_beyms/extracted/LFM-BeyMS/'
ev = pd.read_csv(B + 'dataset/events.csv', dtype=np.int64)
res = {'columns': list(ev.columns), 'event_rows': len(ev),
       'distinct_artists': int(ev.artist_id.nunique()), 'distinct_albums': int(ev.album_id.nunique())}
u = pd.factorize(ev.user_id)[0].astype(np.int64)
i = pd.factorize(ev.track_id)[0].astype(np.int64)
res['basic'] = basic_stats(u, i)
res['unique_pairs'] = unique_pairs(u, i)
ts = ev.timestamp
res['ts_min'] = int(ts.min()); res['ts_max'] = int(ts.max())
res['ts_min_utc'] = str(pd.to_datetime(ts.min(), unit='s')); res['ts_max_utc'] = str(pd.to_datetime(ts.max(), unit='s'))
res['kcore'] = [kcore(u, i, k) for k in (3, 5, 10)]
# icerik dosyalari kapsami (dataset events'teki tekil track_id'lere gore)
tracks = set(ev.track_id.unique())
res['n_tracks_in_events'] = len(tracks)
cov = {}
af = pd.read_csv(B + 'creation/acoustic_features_lfm_id.tsv', sep='\t')
afs = set(af.track_id.astype(np.int64))
cov['creation/acoustic_features_lfm_id.tsv'] = dict(rows=len(af), tracks_in_file=len(afs), covered=len(tracks & afs))
for name in ('dataset/genre_annotations.csv', 'creation/genre_annotations.csv'):
    g = pd.read_csv(B + name)
    gs = set(g.track_id.astype(np.int64))
    cov[name] = dict(rows=len(g), tracks_in_file=len(gs), covered=len(tracks & gs))
for k, v in cov.items():
    v['coverage'] = v['covered'] / len(tracks)
res['coverage'] = cov
users = pd.read_csv(B + 'dataset/beyms.csv').user_id.nunique(), pd.read_csv(B + 'dataset/ms.csv').user_id.nunique()
res['beyms_users_file'], res['ms_users_file'] = users
json.dump(res, open('results_lfm.json', 'w'), indent=1)
print(json.dumps(res, indent=1))
