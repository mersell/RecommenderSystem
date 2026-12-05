import json, sys
import pandas as pd

path = 'data/music4all_onion/userid_trackid_timestamp.tsv.bz2'
years = {}
n = 0
n1970_jan1 = 0
min_all = max_all = None
min_non1970 = max_non1970 = None
bad_format = 0
ex1970 = []
for ch in pd.read_csv(path, sep='\t', usecols=['timestamp'], dtype=str, chunksize=1_000_000):
    s = ch['timestamp']
    n += len(s)
    bad_format += int((s.str.len() != 19).sum())
    y = s.str.slice(0, 4)
    for k, v in y.value_counts().items():
        years[k] = years.get(k, 0) + int(v)
    n1970_jan1 += int(s.str.startswith('1970-01-01').sum())
    if len(ex1970) < 5:
        ex1970 += s[s.str.startswith('1970')].head(5).tolist()
    mn, mx = s.min(), s.max()
    min_all = mn if min_all is None else min(min_all, mn)
    max_all = mx if max_all is None else max(max_all, mx)
    r = s[~s.str.startswith('1970')]
    if len(r):
        a, b = r.min(), r.max()
        min_non1970 = a if min_non1970 is None else min(min_non1970, a)
        max_non1970 = b if max_non1970 is None else max(max_non1970, b)
    print('rows', n, file=sys.stderr, flush=True)
res = dict(total_rows=n, bad_format_len_not_19=bad_format,
           rows_1970_01_01=n1970_jan1, rows_year_1970=years.get('1970', 0),
           examples_1970=ex1970[:5],
           min_all=min_all, max_all=max_all,
           min_excluding_1970=min_non1970, max_excluding_1970=max_non1970,
           rows_per_year=dict(sorted(years.items())))
json.dump(res, open('results_m4a_dates.json', 'w'), indent=1)
print(json.dumps(res, indent=1))
