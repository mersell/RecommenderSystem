"""Ortak analiz fonksiyonlari. Hicbir metodoloji karari icermez; sadece sayar."""
import numpy as np


def describe(arr):
    arr = np.asarray(arr)
    return dict(min=int(arr.min()), median=float(np.median(arr)),
                mean=float(arr.mean()), max=int(arr.max()))


def basic_stats(u, i):
    """u, i: 0..n-1 tamsayi kodlu dizi (her satir bir etkilesim satiri)."""
    nu = int(u.max()) + 1
    ni = int(i.max()) + 1
    n = len(u)
    uc = np.bincount(u, minlength=nu)
    ic = np.bincount(i, minlength=ni)
    uc = uc[uc > 0]
    ic = ic[ic > 0]
    nu, ni = len(uc), len(ic)
    return dict(users=nu, items=ni, rows=n,
                density=n / (nu * ni),
                per_user=describe(uc), per_item=describe(ic))


def unique_pairs(u, i):
    key = u.astype(np.uint64) * np.uint64(int(i.max()) + 1) + i.astype(np.uint64)
    return len(np.unique(key))


def kcore(u, i, k):
    """Yinelemeli k-core: kullanici VE oge icin satir sayisi >= k olana kadar tekrarla.
    Satir sayisi (etkilesim satiri) uzerinden sayar, tekil cift uzerinden degil."""
    nu, ni = int(u.max()) + 1, int(i.max()) + 1
    mask = np.ones(len(u), bool)
    while True:
        uc = np.bincount(u[mask], minlength=nu)
        ic = np.bincount(i[mask], minlength=ni)
        new = mask & (uc[u] >= k) & (ic[i] >= k)
        if new.sum() == mask.sum():
            break
        mask = new
    uu = np.unique(u[mask]).size
    ii = np.unique(i[mask]).size
    return dict(k=k, users=int(uu), items=int(ii), rows=int(mask.sum()))
