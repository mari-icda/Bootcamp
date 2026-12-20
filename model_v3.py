"""Learn conditional ranking scores and save predictions for each model."""
import argparse
from pathlib import Path

from catboost import CatBoostClassifier,CatBoostRanker,Pool
import numpy as np
import polars as pl

from rank import BASE_EXCLUDE, Metric, groups_of, normalized

# name -> loss, depth, shrinkage, seed, number of trees
CONFIG={
    'lexical':('CrossEntropy',7,.13,341,240),
    'lex_small':('CrossEntropy',5,.15,829,300),
    'action':('CrossEntropy',6,.16,134,180),
    'context':('CrossEntropy',7,.14,229,240),
    'listwise':('QuerySoftMax',6,.18,932,250),
    'shallow':('CrossEntropy',5,.18,824,320),
    'compact':('CrossEntropy',6,.13,2026,270),
}

def train_model(part,mode,rounds=None):
    fit=pl.read_parquet(f'{part}_fit_v3.parquet')
    ev=pl.read_parquet(f'{part}_eval_v3.parquet')
    if mode.startswith('lex'):
        fit_terms=pl.read_parquet(f'{part}_fit_lex.parquet')
        eval_terms=pl.read_parquet(f'{part}_eval_lex.parquet')
        keys=['search_id','item_id']
        assert fit_terms.select(keys).equals(fit.select(keys))
        assert eval_terms.select(keys).equals(ev.select(keys))
        fit=fit.hstack(fit_terms.drop(keys))
        ev=ev.hstack(eval_terms.drop(keys))
    names=[k for k in fit.columns if k not in BASE_EXCLUDE]
    if mode in ('shallow','compact','lex_small'):
        names=[k for k in names if '_history_' not in k and
               k not in ('location_id','group_price_min','group_title_count','group_location_diversity')]
    if mode=='compact':
        names=[k for k in names if not k.endswith(('_vs_max','_vs_min','_vs_median','_group_rank','_group_max_gap'))
               and k not in ('user_views_7d','user_known','age_fraction','group_pctr_std','group_pctr_max','pctr_group_mean')]
    loss,depth,eta,seed,iterations=CONFIG[mode]
    if rounds:
        iterations=rounds
    groups=groups_of(fit)
    y=fit['target'].to_numpy().astype(np.float32)
    train_metric=Metric(groups,y)
    target=y/train_metric.iideal[train_metric.group]
    if mode=='action':
        # Increase influence of searches with a contact while preserving the within-search gains.
        importance=np.maximum.reduceat(y,train_metric.starts)
        sample_weights=np.where(importance[train_metric.group]==3,3.,1.)
    else:
        sample_weights=None
    x=fit.select(names).to_numpy()
    xv=ev.select(names).to_numpy()
    del fit
    settings=dict(iterations=iterations,depth=depth,learning_rate=eta,loss_function=loss,
                  random_seed=seed,l2_leaf_reg=5,random_strength=.5,border_count=96,thread_count=7,
                  allow_writing_files=False,verbose=80)
    if loss=='QuerySoftMax':
        model=CatBoostRanker(**settings)
        train_pool=Pool(x,target,group_id=train_metric.group)
    else:
        model=CatBoostClassifier(**settings)
        train_pool=Pool(x,target,weight=sample_weights)
    print('model',mode,x.shape,flush=True)
    model.fit(train_pool)
    if part=='test':
        score=model.predict(xv,prediction_type='RawFormulaVal') if loss=='CrossEntropy' else model.predict(xv)
        np.save(f'test_{mode}.npy',score)
        return
    metric=Metric(groups_of(ev),ev['target'].to_numpy().astype(float))
    best=-1
    for n in list(range(60,iterations,30))+[iterations]:
        if loss=='CrossEntropy':
            score=model.predict(xv,ntree_end=n,prediction_type='RawFormulaVal',thread_count=7)
        else:
            score=model.predict(xv,ntree_end=n,thread_count=7)
        result=metric.score(score)
        print(mode,n,round(result,7),flush=True)
        if result>best:
            best=result
            np.save(f'train_{mode}.npy',score)
            Path(f'rounds_{mode}.txt').write_text(str(n))

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('part',choices=['train','test'])
    parser.add_argument('mode',choices=list(CONFIG))
    parser.add_argument('--rounds',type=int)
    args=parser.parse_args()
    train_model(args.part,args.mode,args.rounds)
