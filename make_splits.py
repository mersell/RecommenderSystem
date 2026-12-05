"""k=5 (yinelemeli, satir bazli) + kullanici basina zamansal split (son n//5 satir = test)
+ cold-item exclusion (train'de hic gecmeyen ogelerin TEST satirlari cikarilir) + dedup YOK.
Cikti: splits/train_<ds>.parquet, splits/test_<ds>.parquet (kullanici, zaman, ozgun sira siralamasiyla)."""
import json, os, sys
import numpy as np, pandas as pd
import pyarrow as pa, pyarrow.parquet as pq
from split_eval import kcore_mask, gen_contiguous, gen_by_user_range, BLK

OUT = 'splits'
os.makedirs(OUT, exist_ok=True)


def sorted_blocks(gen):
    """gen'den gelen (uu, ii, tt) bloklarini (kullanici, zaman, ozgun sira) ile siralar; is_test isaretler."""
    for uu, ii, tt in gen:
        if len(uu) == 0:
            continue
        o = np.lexsort((tt, uu))
        uu = uu[o]; ii = ii[o]; tt = tt[o]
        ch = np.r_[True, uu[1:] != uu[:-1]]
        st = np.flatnonzero(ch)
        ln = np.diff(np.r_[st, len(uu)])
        rid = np.cumsum(ch) - 1
        pos = np.arange(len(uu)) - st[rid]
        n_u = ln[rid]
        yield uu, ii, tt, pos >= n_u - n_u // 5


def run(name, U, I, T, user_raw, item_raw):
    """user_raw / item_raw: kod -> ozgun id (None ise kodun kendisi ozgun id'dir; item_raw str dizi olabilir)."""
    nu, ni = int(U.max()) + 1, int(I.max()) + 1
    runs = 1 + int((U[1:] != U[:-1]).sum())
    contiguous = runs == len(np.unique(U))
    mask = kcore_mask(U, I, 5, nu, ni)
    G = (gen_contiguous if contiguous else gen_by_user_range)
    rows_k5 = int(mask.sum())
    # gecis 1: train'deki oge sayilari
    tr_i = np.zeros(ni, np.int64); n_tr = n_te = 0
    for uu, ii, tt, is_te in sorted_blocks(G(U, I, T, mask, nu)):
        tr_i += np.bincount(ii[~is_te], minlength=ni)
        n_tr += int((~is_te).sum()); n_te += int(is_te.sum())
    print(name, 'pass1 done', n_tr, n_te, file=sys.stderr, flush=True)
    # gecis 2: yaz
    str_items = item_raw is not None and item_raw.dtype == object
    dic = pa.array(item_raw) if str_items else None
    item_t = pa.dictionary(pa.int32(), pa.string()) if str_items else pa.int64()
    schema = pa.schema([('user_id', pa.int64()), ('item_id', item_t), ('timestamp', pa.int64())])
    wtr = pq.ParquetWriter(f'{OUT}/train_{name}.parquet', schema, compression='zstd')
    wte = pq.ParquetWriter(f'{OUT}/test_{name}.parquet', schema, compression='zstd')

    def tbl(uu, ii, tt):
        ur = uu.astype(np.int64) if user_raw is None else user_raw[uu].astype(np.int64)
        if str_items:
            it = pa.DictionaryArray.from_arrays(pa.array(ii.astype(np.int32)), dic)
        else:
            it = pa.array((ii if item_raw is None else item_raw[ii]).astype(np.int64))
        return pa.Table.from_arrays([pa.array(ur), it, pa.array(tt.astype(np.int64))], schema=schema)

    tr = te = cold = 0; cold_items = np.zeros(ni, bool)
    for uu, ii, tt, is_te in sorted_blocks(G(U, I, T, mask, nu)):
        trm = ~is_te
        tem = is_te & (tr_i[ii] > 0)
        cm = is_te & (tr_i[ii] == 0)
        cold += int(cm.sum()); cold_items[ii[cm]] = True
        if trm.any():
            wtr.write_table(tbl(uu[trm], ii[trm], tt[trm])); tr += int(trm.sum())
        if tem.any():
            wte.write_table(tbl(uu[tem], ii[tem], tt[tem])); te += int(tem.sum())
    wtr.close(); wte.close()
    r = dict(dataset=name, users_contiguous_in_file=bool(contiguous), rows_before_k5=len(U), rows_after_k5=rows_k5,
             train_rows=tr, test_rows_before_cold=n_te, cold_item_test_rows_removed=cold,
             cold_items=int(cold_items.sum()), final_test_rows=te,
             new_test_ratio=te / (tr + te), old_test_ratio=n_te / (n_tr + n_te),
             pass1_train_rows=n_tr)
    assert tr == n_tr and tr + n_te == rows_k5 and te + cold == n_te
    for k in ('train', 'test'):
        p = f'{OUT}/{k}_{name}.parquet'
        r[f'{k}_file'] = os.path.abspath(p); r[f'{k}_bytes'] = os.path.getsize(p)
        r[f'{k}_parquet_rows'] = pq.ParquetFile(p).metadata.num_rows
    json.dump(r, open(f'results_final_split_{name}.json', 'w'), indent=1)
    print(json.dumps(r, indent=1))


if __name__ == '__main__':
    which = sys.argv[1]
    if which == 'yambda':
        df = pd.read_parquet('data/yambda/listens.parquet', columns=['uid', 'item_id', 'timestamp'])
        u, uu_ = pd.factorize(df.uid.to_numpy()); i, ii_ = pd.factorize(df.item_id.to_numpy())
        t = df.timestamp.to_numpy().astype(np.int64); del df
        u = u.astype(np.int64); i = i.astype(np.int64)
        if 1 + int((u[1:] != u[:-1]).sum()) != u.max() + 1:
            o = np.argsort(u, kind='stable'); u, i, t = u[o], i[o], t[o]
        run('yambda', u, i, t, np.asarray(uu_), np.asarray(ii_))
    elif which == 'lfm':
        df = pd.read_csv('data/lfm_beyms/extracted/LFM-BeyMS/dataset/events.csv', usecols=['user_id', 'track_id', 'timestamp'], dtype=np.int64)
        u, uu_ = pd.factorize(df.user_id.to_numpy()); i, ii_ = pd.factorize(df.track_id.to_numpy())
        t = df.timestamp.to_numpy().astype(np.int64); del df
        u = u.astype(np.int64); i = i.astype(np.int64)
        if 1 + int((u[1:] != u[:-1]).sum()) != u.max() + 1:
            o = np.argsort(u, kind='stable'); u, i, t = u[o], i[o], t[o]
        run('lfm_beyms', u, i, t, np.asarray(uu_), np.asarray(ii_))
    elif which == 'm4a':
        D = 'tmp_m4a'
        u = np.load(f'{D}/u.npy', mmap_mode='r'); i = np.load(f'{D}/i.npy', mmap_mode='r'); t = np.load(f'{D}/t.npy', mmap_mode='r')
        tracks = pd.read_csv(f'{D}/tracks.csv').track_id.to_numpy(dtype=object)
        run('music4all_onion', u, i, t, None, tracks)
