import json, glob, os, tarfile, bz2
import numpy as np, pandas as pd

D = 'data/music4all_onion/'
cnt = set(pd.read_csv('m4a_tracks_in_count.csv').track_id)
ts = set(pd.read_csv('m4a_tracks_in_ts.csv').track_id) if os.path.exists('m4a_tracks_in_ts.csv') else None
res = {'tracks_count_file': len(cnt), 'tracks_ts_file': None if ts is None else len(ts)}
if ts is not None:
    res['count_ts_same_track_set'] = cnt == ts
    res['tracks_union'] = len(cnt | ts)
files = sorted(f for f in glob.glob(D + 'id_*.tsv.bz2'))
cov = {}
for f in files:
    with bz2.open(f, 'rt') as fh:
        header = fh.readline().rstrip('\n').split('\t')
    s = pd.read_csv(f, sep='\t', usecols=[0], dtype=str).iloc[:, 0]
    ids = set(s)
    d = dict(first_col=header[0], n_columns=len(header), rows=len(s), distinct_ids=len(ids),
             covered_of_count_tracks=len(ids & cnt), coverage_count=len(ids & cnt) / len(cnt))
    if ts is not None:
        d['covered_of_ts_tracks'] = len(ids & ts); d['coverage_ts'] = len(ids & ts) / len(ts)
    cov[os.path.basename(f)] = d
    print(os.path.basename(f), d, flush=True)
res['coverage'] = cov
# processed_lyrics.tar.gz
with tarfile.open(D + 'processed_lyrics.tar.gz') as t:
    names = [m.name for m in t.getmembers() if m.isfile()]
stems = {os.path.splitext(os.path.basename(n))[0] for n in names}
res['processed_lyrics'] = dict(files=len(names), example=names[:3],
                               covered_of_count_tracks=len(stems & cnt), coverage_count=len(stems & cnt) / len(cnt))
if ts is not None:
    res['processed_lyrics']['covered_of_ts_tracks'] = len(stems & ts)
    res['processed_lyrics']['coverage_ts'] = len(stems & ts) / len(ts)
json.dump(res, open('results_m4a_coverage.json', 'w'), indent=1)
print(json.dumps(res['processed_lyrics'], indent=1))
