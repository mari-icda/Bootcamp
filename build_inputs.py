from pathlib import Path

import polars as pl

for part in ('train', 'test'):
    source = Path('inputs') / f'{part}.csv.gz'
    if not source.is_file():
        raise FileNotFoundError(source)
    pl.read_csv(source, infer_schema_length=10_000).write_parquet(f'{part}.parquet')
