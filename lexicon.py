"""Estimate word-level preferences on separate days and compare prices by title terms."""
import sys
import numpy as np
import polars as pl
from scipy.sparse import csr_matrix

from context_features import tokens
from rank import KEYS, Metric, groups_of

def term_matrix(titles):
    vocabulary={}
    indices=[]
    splits=[0]
    for title in titles:
        for word in dict.fromkeys(tokens(title)):
            indices.append(vocabulary.setdefault(word,len(vocabulary)))
        splits.append(len(indices))
    return csr_matrix((np.ones(len(indices),np.float32),np.asarray(indices,dtype=np.int32),
                       np.asarray(splits,dtype=np.int32)),shape=(len(titles),len(vocabulary)))

def create(part):
    cols=KEYS+['day','title','price','pctr']
    fit=pl.read_parquet('train_subset.parquet')
    if part=='train':
        eval_frame=fit.filter(pl.col('day')>=3)
        fit=fit.filter(pl.col('day')<3)
    else:
        eval_frame=pl.read_parquet('test_subset.parquet')
    frame=pl.concat([fit.select(cols),eval_frame.select(cols)])
    y=fit['target'].to_numpy().astype(float)
    metric=Metric(groups_of(fit),y)
    target=y/metric.iideal[metric.group]
    centered=target-np.repeat(np.add.reduceat(target,metric.starts)/groups_of(fit),groups_of(fit))
    price=np.log1p(frame['price'].to_numpy().clip(0))
    prior=frame['pctr'].to_numpy()
    matrix=term_matrix(frame['title'])
    print('term matrix',matrix.shape,matrix.nnz,flush=True)
    days=fit['day'].to_numpy()
    result={}
    for day in [*np.unique(days),-1]:
        src=np.flatnonzero(days!=day)
        dst=np.flatnonzero(days==day) if day>=0 else np.arange(fit.height,frame.height)
        source=matrix[src].T
        subset=matrix[dst]
        count=np.asarray(source.sum(axis=1)).ravel()
        mass=(source@centered[src])
        weight=count/(count+30)
        averages=source@price[src]/np.maximum(count,1)
        pct=source@prior[src]/np.maximum(count,1)
        divisor=np.maximum(.01,subset@weight)
        def add(name,values):
            if name not in result:
                result[name]=np.empty(frame.height,np.float32)
            result[name][dst]=values
        add('term_count',np.asarray(subset.sum(axis=1)).ravel())
        add('term_reliability',divisor)
        add('term_price_gap',price[dst]-(subset@(weight*averages))/divisor)
        add('term_pctr_gap',prior[dst]-(subset@(weight*pct))/divisor)
        for smoothing in [30,350]:
            effect=mass/(count+smoothing)
            add(f'term_score_{smoothing}',subset@effect)
            add(f'term_score_avg_{smoothing}',(subset@effect)/np.maximum(1,divisor))
            add(f'term_positive_{smoothing}',subset@effect.clip(0))
            add(f'term_negative_{smoothing}',subset@effect.clip(max=0))
            add(f'term_min_{smoothing}',subset.multiply(effect).min(axis=1).toarray().ravel())
            add(f'term_max_{smoothing}',subset.multiply(effect).max(axis=1).toarray().ravel())
    out=frame.select(KEYS).hstack(pl.DataFrame(result))
    c=pl.col
    out=out.with_columns([(c(k)-c(k).mean().over('search_id')).alias(k+'_centered') for k in result])
    for section,frame_part in [('fit',out.head(fit.height)),('eval',out.slice(fit.height))]:
        frame_part.write_parquet(f'{part}_{section}_lex.parquet')
if __name__=='__main__':
    create(sys.argv[1])
