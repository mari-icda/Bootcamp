from base64 import b64decode
from pathlib import Path
import sys
import zlib

import numpy as np
import polars as pl

csv_path, packed_path = sys.argv[1:] if len(sys.argv)>1 else ('submission.csv','submission-top10.txt')
keys = ['search_id','item_id']
src = pl.read_csv('inputs/sample_submission.csv',schema_overrides={c:pl.String for c in keys}).select(keys)
output = pl.read_csv(csv_path,schema_overrides={**{c:pl.String for c in keys},'score':pl.Float64})
assert output.columns==[*keys,'score'] and output.select(keys).equals(src)
assert output['score'].is_finite().all() and output['score'].null_count()==0
assert output.select(pl.struct(keys).n_unique()).item()==output.height
s = output.sort(keys).with_columns((pl.col('item_id').cum_count().over('search_id')-1).alias('pos'))
s = s.sort(['search_id','score','item_id'],descending=[False,True,False])
s = s.filter(pl.col('item_id').cum_count().over('search_id')<=10)
header, data_id, base = Path(packed_path).read_text().splitlines()
assert header=='BOOTCAMP-TOP10-1' and len(data_id)==64
assert np.array_equal(np.frombuffer(zlib.decompress(b64decode(base)),dtype='u1'),s['pos'].to_numpy())
print('checked rows',output.height,'searches', output['search_id'].n_unique(),'top-ten indices',s.height)
