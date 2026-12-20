"""Keep the evaluation universe for feature extraction."""
import polars as pl
from rank import only_positive

for name in ('train','test'):
    frame=pl.read_parquet(name+'.parquet')
    if name=='train':
        frame=only_positive(frame)
    frame.write_parquet(name+'_subset.parquet')
    print(name,frame.height)
