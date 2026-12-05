"""Music4All timestamp dosyasini int32 npy dizilerine (user, track_kodu, epoch_saniye) cevirir."""
import os, sys
import numpy as np, pandas as pd

path = 'data/music4all_onion/userid_trackid_timestamp.tsv.bz2'
N = 252_984_396
os.makedirs('tmp_m4a', exist_ok=True)
u = np.lib.format.open_memmap('tmp_m4a/u.npy', mode='w+', dtype=np.int32, shape=(N,))
i = np.lib.format.open_memmap('tmp_m4a/i.npy', mode='w+', dtype=np.int32, shape=(N,))
t = np.lib.format.open_memmap('tmp_m4a/t.npy', mode='w+', dtype=np.int32, shape=(N,))
tracks = pd.Index([], dtype=object)
pos = 0
for ch in pd.read_csv(path, sep='\t', chunksize=2_000_000,
                      dtype={'user_id': np.int64, 'track_id': str, 'timestamp': str}):
    codes = tracks.get_indexer(ch['track_id'])
    miss = codes < 0
    if miss.any():
        tracks = tracks.append(pd.Index(ch['track_id'][miss].unique()))
        codes = tracks.get_indexer(ch['track_id'])
    ts = pd.to_datetime(ch['timestamp'], format='%Y-%m-%d %H:%M:%S').astype('int64') // 10**9
    n = len(ch)
    u[pos:pos + n] = ch['user_id'].to_numpy(); i[pos:pos + n] = codes; t[pos:pos + n] = ts.to_numpy()
    pos += n
    print('rows', pos, file=sys.stderr, flush=True)
assert pos == N, pos
u.flush(); i.flush(); t.flush()
pd.Series(tracks).to_csv('tmp_m4a/tracks.csv', index=False, header=['track_id'])
print('done', pos, len(tracks))
