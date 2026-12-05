import json
import numpy as np
import pyarrow.parquet as pq
from analysis_common import basic_stats, kcore, unique_pairs

t = pq.read_table('data/yambda/listens.parquet', columns=['uid', 'item_id', 'timestamp'])
u = t['uid'].to_numpy().astype(np.int64)
i = t['item_id'].to_numpy().astype(np.int64)
ts = t['timestamp'].to_numpy()
del t
res = {'raw_user_id_max': int(u.max()), 'raw_item_id_max': int(i.max())}
# kodlama (bos id'ler olabilir)
_, u = np.unique(u, return_inverse=True)
_, i = np.unique(i, return_inverse=True)
u = u.astype(np.int64); i = i.astype(np.int64)
res['basic'] = basic_stats(u, i)
res['unique_pairs'] = unique_pairs(u, i)
res['ts_raw_min'] = int(ts.min()); res['ts_raw_max'] = int(ts.max())
res['ts_span_seconds_x5'] = int(ts.max() - ts.min()) * 5
res['ts_span_days'] = (int(ts.max()) - int(ts.min())) * 5 / 86400
res['kcore'] = [kcore(u, i, k) for k in (3, 5, 10)]
json.dump(res, open('results_yambda.json', 'w'), indent=1)
print(json.dumps(res, indent=1))
