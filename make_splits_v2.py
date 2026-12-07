"""Sizintisiz sira (v2), kullanici bazli zamansal split, dedup YOK:
  1) test = her kullanicinin (ham veride) son n//5 satiri
  2) validation = kalan satirlarin son %10'u (m//10)
  3) k=5 (yinelemeli, satir bazli) YALNIZCA train'e
  4) validation/test'ten, filtrelenmis train'de olmayan kullanici ve ogelerin satirlari cikarilir
Ek (final degerlendirme icin): trainval = k=5 yalnizca (train+validation) uzerine; test_final = test'in trainval'a gore temizlenmisi.
Esit zaman damgasinda dosyadaki ozgun sira korunur.
Cikti: splits_v2/{train,val,test,trainval,test_final}_<ds>.parquet, results_v2_<ds>.json"""
import json, os, sys
import numpy as np, pandas as pd
import pyarrow as pa, pyarrow.parquet as pq

BLK = 20_000_000
OUT = 'splits_v2'


def user_ranges(U, nu, blk):
    """Her biri yaklasik blk satirlik kullanici kodu araliklari."""
    uc = np.zeros(nu, np.int64)
    for a in range(0, len(U), blk):
        uc += np.bincount(U[a:a + blk], minlength=nu)
    cum = np.cumsum(uc)
    lo = 0
    while lo < nu:
        base = cum[lo - 1] if lo else 0
        hi = min(max(int(np.searchsorted(cum, base + blk, side='right')), lo + 1), nu)
        yield lo, hi
        lo = hi


def sorted_index_blocks(U, T, ranges, blk):
    """Her aralik icin satir indekslerini (kullanici, zaman, ozgun sira) sirasiyla verir."""
    for lo, hi in ranges:
        idx = []
        for a in range(0, len(U), blk):
            uu = U[a:a + blk]
            sel = np.flatnonzero((uu >= lo) & (uu < hi))
            if len(sel):
                idx.append(sel + a)
        if not idx:
            continue
        idx = np.concatenate(idx)  # artan: ozgun sira
        o = np.lexsort((T[idx], U[idx]))  # stabil
        print('range', lo, hi, len(idx), file=sys.stderr, flush=True)
        yield idx[o]


def label_rows(U, T, ranges, blk):
    """0=train, 1=validation, 2=test."""
    lab = np.zeros(len(U), np.int8)
    for idx in sorted_index_blocks(U, T, ranges, blk):
        uu = U[idx]
        ch = np.r_[True, uu[1:] != uu[:-1]]
        st = np.flatnonzero(ch)
        ln = np.diff(np.r_[st, len(uu)])
        rid = np.cumsum(ch) - 1
        pos = np.arange(len(uu)) - st[rid]
        n = ln[rid]
        n_test = n // 5
        n_val = (n - n_test) // 10
        l = np.zeros(len(uu), np.int8)
        l[pos >= n - n_test - n_val] = 1
        l[pos >= n - n_test] = 2
        lab[idx] = l
    return lab


def kcore(U, I, init, k, nu, ni, blk):
    mask = init.copy()
    while True:
        uc = np.zeros(nu, np.int64); ic = np.zeros(ni, np.int64)
        for a in range(0, len(U), blk):
            m = mask[a:a + blk]
            uc += np.bincount(U[a:a + blk][m], minlength=nu)
            ic += np.bincount(I[a:a + blk][m], minlength=ni)
        removed = 0
        for a in range(0, len(U), blk):
            m = mask[a:a + blk]
            new = m & (uc[U[a:a + blk]] >= k) & (ic[I[a:a + blk]] >= k)
            removed += int(m.sum() - new.sum())
            mask[a:a + blk] = new
        print('kcore removed', removed, file=sys.stderr, flush=True)
        if removed == 0:
            return mask, uc, ic  # uc/ic: son (filtrelenmis) sayimlar


def clean(U, I, lab, code, uc, ic, blk):
    out = np.zeros(len(U), bool)
    for a in range(0, len(U), blk):
        out[a:a + blk] = (lab[a:a + blk] == code) & (uc[U[a:a + blk]] > 0) & (ic[I[a:a + blk]] > 0)
    return out


def build_masks(U, I, T, nu, ni, blk=BLK):
    ranges = list(user_ranges(U, nu, blk))
    lab = label_rows(U, T, ranges, blk)
    train, uc, ic = kcore(U, I, lab == 0, 5, nu, ni, blk)
    trainval, uc2, ic2 = kcore(U, I, lab <= 1, 5, nu, ni, blk)
    masks = {'train': train, 'val': clean(U, I, lab, 1, uc, ic, blk), 'test': clean(U, I, lab, 2, uc, ic, blk),
             'trainval': trainval, 'test_final': clean(U, I, lab, 2, uc2, ic2, blk)}
    stats = {'rows_raw': len(U), 'raw_split': {n: int((lab == c).sum()) for c, n in enumerate(('train', 'val', 'test'))}}
    for name, m in masks.items():
        u_seen = np.zeros(nu, bool); i_seen = np.zeros(ni, bool)
        for a in range(0, len(U), blk):
            u_seen[U[a:a + blk][m[a:a + blk]]] = True
            i_seen[I[a:a + blk][m[a:a + blk]]] = True
        stats[name] = dict(rows=int(m.sum()), users=int(u_seen.sum()), items=int(i_seen.sum()))
    for name, c1, c2 in (('train', uc, ic), ('trainval', uc2, ic2)):
        assert c1[c1 > 0].min() >= 5 and c2[c2 > 0].min() >= 5, name
    stats['removed_in_cleaning'] = {
        'val': stats['raw_split']['val'] - stats['val']['rows'],
        'test': stats['raw_split']['test'] - stats['test']['rows'],
        'test_final': stats['raw_split']['test'] - stats['test_final']['rows']}
    return ranges, masks, stats


def run(name, U, I, T, user_raw, item_raw):
    nu, ni = int(U.max()) + 1, int(I.max()) + 1
    ranges, masks, stats = build_masks(U, I, T, nu, ni)
    os.makedirs(OUT, exist_ok=True)
    str_items = item_raw.dtype == object
    dic = pa.array(item_raw) if str_items else None
    item_t = pa.dictionary(pa.int32(), pa.string()) if str_items else pa.int64()
    schema = pa.schema([('user_id', pa.int64()), ('item_id', item_t), ('timestamp', pa.int64())])
    paths = {k: f'{OUT}/{k}_{name}.parquet' for k in masks}
    writers = {k: pq.ParquetWriter(p, schema, compression='zstd') for k, p in paths.items()}
    for idx in sorted_index_blocks(U, T, ranges, BLK):
        for k, m in masks.items():
            s = idx[m[idx]]
            if not len(s):
                continue
            ur = U[s] if user_raw is None else user_raw[U[s]]
            if str_items:
                it = pa.DictionaryArray.from_arrays(pa.array(I[s].astype(np.int32)), dic)
            else:
                it = pa.array(item_raw[I[s]].astype(np.int64))
            writers[k].write_table(pa.Table.from_arrays(
                [pa.array(ur.astype(np.int64)), it, pa.array(T[s].astype(np.int64))], schema=schema))
    for w in writers.values():
        w.close()
    for k, p in paths.items():
        assert pq.ParquetFile(p).metadata.num_rows == stats[k]['rows'], k
        stats[k]['bytes'] = os.path.getsize(p)
    stats = dict(dataset=name, **stats)
    json.dump(stats, open(f'results_v2_{name}.json', 'w'), indent=1)
    print(json.dumps(stats, indent=1))


if __name__ == '__main__':
    which = sys.argv[1]
    if which == 'm4a':
        D = 'tmp_m4a'
        u = np.load(f'{D}/u.npy', mmap_mode='r'); i = np.load(f'{D}/i.npy', mmap_mode='r'); t = np.load(f'{D}/t.npy', mmap_mode='r')
        tracks = pd.read_csv(f'{D}/tracks.csv').track_id.to_numpy(dtype=object)
        run('music4all_onion', u, i, t, None, tracks)
    else:
        if which == 'yambda':
            df = pd.read_parquet('data/yambda/listens.parquet', columns=['uid', 'item_id', 'timestamp'])
            cu, ci, name = 'uid', 'item_id', 'yambda'
        elif which == 'lfm':
            df = pd.read_csv('data/lfm_beyms/extracted/LFM-BeyMS/dataset/events.csv', usecols=['user_id', 'track_id', 'timestamp'], dtype=np.int64)
            cu, ci, name = 'user_id', 'track_id', 'lfm_beyms'
        else:
            sys.exit('yambda | lfm | m4a')
        u, uraw = pd.factorize(df[cu].to_numpy()); i, iraw = pd.factorize(df[ci].to_numpy())
        t = df.timestamp.to_numpy().astype(np.int64); del df
        run(name, u.astype(np.int64), i.astype(np.int64), t, np.asarray(uraw), np.asarray(iraw))
