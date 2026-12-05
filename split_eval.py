"""k=5 yinelemeli k-core (satir bazli) + kullanici basina zamansal split (son %20 = test).
Kural: test satiri sayisi = n_u // 5 (asagi yuvarlama). Esit zaman damgasinda dosyadaki ozgun sira korunur.
Sadece sayim yapar; split dosyasi yazmaz."""
import json, os, sys
import numpy as np, pandas as pd

BLK = 20_000_000


def kcore_mask(U, I, k, nu, ni):
    n = len(U)
    mask = np.ones(n, bool)
    while True:
        uc = np.zeros(nu, np.int64); ic = np.zeros(ni, np.int64)
        for a in range(0, n, BLK):
            m = mask[a:a + BLK]
            uc += np.bincount(U[a:a + BLK][m], minlength=nu)
            ic += np.bincount(I[a:a + BLK][m], minlength=ni)
        changed = 0
        for a in range(0, n, BLK):
            m = mask[a:a + BLK]
            new = m & (uc[U[a:a + BLK]] >= k) & (ic[I[a:a + BLK]] >= k)
            changed += int(m.sum() - new.sum())
            mask[a:a + BLK] = new
        print('kcore iter, removed', changed, file=sys.stderr, flush=True)
        if changed == 0:
            return mask


def blocks(U):
    n = len(U); a = 0
    while a < n:
        b = min(a + BLK, n)
        while b < n and U[b] == U[b - 1]:
            nxt = np.flatnonzero(U[b:b + 1_000_000] != U[b - 1])
            b = b + (int(nxt[0]) if len(nxt) else min(1_000_000, n - b))
        yield a, b
        a = b


def gen_contiguous(U, I, T, mask, nu):
    for a, b in blocks(U):
        keep = mask[a:b]
        yield U[a:b][keep], I[a:b][keep], T[a:b][keep]


def gen_by_user_range(U, I, T, mask, nu):
    """Kullanicilar bitisik degilse: kullanici ID araliklarina bol; her aralik icin dosyayi sirayla tara,
    satirlari ozgun sirada topla (tum satirlari ayni blokta olan kullanicilar)."""
    n = len(U)
    uc = np.zeros(nu, np.int64)
    for a in range(0, n, BLK):
        b = min(a + BLK, n)
        uc += np.bincount(U[a:b][mask[a:b]], minlength=nu)
    cum = np.cumsum(uc)
    lo = 0
    while lo < nu:
        base = cum[lo - 1] if lo else 0
        hi = int(np.searchsorted(cum, base + BLK, side='right'))
        hi = min(max(hi, lo + 1), nu)
        pu, pi, pt = [], [], []
        for a in range(0, n, BLK):
            b = min(a + BLK, n)
            uu = U[a:b]
            sel = mask[a:b] & (uu >= lo) & (uu < hi)
            if sel.any():
                pu.append(uu[sel]); pi.append(I[a:b][sel]); pt.append(T[a:b][sel])
        print('user range', lo, hi, file=sys.stderr, flush=True)
        if pu:
            yield np.concatenate(pu), np.concatenate(pi), np.concatenate(pt)
        lo = hi


def split_stats(gen, ni):
    tr_i = np.zeros(ni, np.int64); te_i = np.zeros(ni, np.int64)
    tr = te = 0; users = users_test = 0; floor_sum = ceil_sum = 0
    for uu, ii, tt in gen:
        if len(uu) == 0:
            continue
        o = np.lexsort((tt, uu))  # stabil: uu birincil, tt ikincil, esitlikte ozgun sira
        uu = uu[o]; ii = ii[o]
        ch = np.r_[True, uu[1:] != uu[:-1]]
        st = np.flatnonzero(ch)
        ln = np.diff(np.r_[st, len(uu)])
        rid = np.cumsum(ch) - 1
        pos = np.arange(len(uu)) - st[rid]
        nu_ = ln[rid]
        is_test = pos >= nu_ - nu_ // 5
        tr += int((~is_test).sum()); te += int(is_test.sum())
        tr_i += np.bincount(ii[~is_test], minlength=ni); te_i += np.bincount(ii[is_test], minlength=ni)
        users += len(ln); users_test += int((ln // 5 > 0).sum())
        floor_sum += int((ln // 5).sum()); ceil_sum += int(((ln + 4) // 5).sum())
    only_te = (tr_i == 0) & (te_i > 0)
    return dict(users=users, users_with_test_rows=users_test,
                items_after_filter=int(((tr_i + te_i) > 0).sum()),
                train_rows=tr, test_rows=te, test_ratio=te / (tr + te),
                items_only_in_test=int(only_te.sum()), test_rows_on_items_not_in_train=int(te_i[only_te].sum()),
                alt_test_rows_if_ceil=ceil_sum, alt_test_rows_if_floor=floor_sum)


def run(U, I, T, nu, ni, name):
    # kullanici bloklari bitisik olmali
    runs = 1 + int((U[1:] != U[:-1]).sum())
    contiguous = runs == len(np.unique(U))
    raw = len(U)
    mask = kcore_mask(U, I, 5, nu, ni)
    r = dict(dataset=name, rows_before=raw, rows_after_kcore5=int(mask.sum()), users_contiguous_in_file=bool(contiguous))
    g = (gen_contiguous if contiguous else gen_by_user_range)(U, I, T, mask, nu)
    r.update(split_stats(g, ni))
    return r


def prep_inmemory(u_raw, i_raw, t):
    u = pd.factorize(u_raw)[0].astype(np.int64); i = pd.factorize(i_raw)[0].astype(np.int64)
    t = np.asarray(t, np.int64)
    runs = 1 + int((u[1:] != u[:-1]).sum())
    if runs != u.max() + 1:
        o = np.argsort(u, kind='stable'); u, i, t = u[o], i[o], t[o]
    return u, i, t


if __name__ == '__main__':
    which = sys.argv[1]
    if which == 'yambda':
        df = pd.read_parquet('data/yambda/listens.parquet', columns=['uid', 'item_id', 'timestamp'])
        u, i, t = prep_inmemory(df.uid.to_numpy(), df.item_id.to_numpy(), df.timestamp.to_numpy()); del df
    elif which == 'lfm':
        df = pd.read_csv('data/lfm_beyms/extracted/LFM-BeyMS/dataset/events.csv', usecols=['user_id', 'track_id', 'timestamp'], dtype=np.int64)
        u, i, t = prep_inmemory(df.user_id.to_numpy(), df.track_id.to_numpy(), df.timestamp.to_numpy()); del df
    elif which == 'm4a':
        D = 'tmp_m4a'
        u = np.load(f'{D}/u.npy', mmap_mode='r'); i = np.load(f'{D}/i.npy', mmap_mode='r'); t = np.load(f'{D}/t.npy', mmap_mode='r')
    res = run(u, i, t, int(u.max()) + 1, int(i.max()) + 1, which)
    json.dump(res, open(f'results_split_{which}.json', 'w'), indent=1)
    print(json.dumps(res, indent=1))
