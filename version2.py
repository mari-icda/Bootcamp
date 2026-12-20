import argparse
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl

from rank import BASE_EXCLUDE, KEYS, Metric, assemble, groups_of, history_features, only_positive

CHECKPOINTS=(20,35,50,65,85,110,145)
BASELINE='original'
MODELS=('cross_text','query_softmax','cross_compact')

def read_data(final, extra):
    train=pl.read_parquet('train_features.parquet')
    if extra:
        train=train.with_row_index('_row')
    if final:
        valid=pl.read_parquet('test_features.parquet')
    else:
        valid=train.filter(pl.col('day')>=3)
        train=train.filter(pl.col('day')<3)
    a,b=history_features(train,valid)
    train=only_positive(train.hstack(a))
    valid=valid.hstack(b)
    if not final:
        valid=only_positive(valid)
    if extra:
        def attach(frame,path,history_names):
            added=pl.read_parquet(path)
            if '_row' in frame.columns:
                added=added.select(pl.all().gather(frame['_row']))
            originals=[c for c in frame.columns if c not in history_names and c!='_row']
            return frame.select(originals).hstack(added).hstack(frame.select(history_names))

        train=attach(train,'train_extra.parquet',a.columns)
        valid=attach(valid,('test' if final else 'train')+'_extra.parquet',b.columns)
    return train,valid

class QueryObjective:
    def __init__(self, groups, target):
        self.groups=groups
        self.starts=np.r_[0,groups.cumsum()[:-1]]
        self.mass=np.add.reduceat(target,self.starts)
        self.target=target

    def __call__(self, score, dataset):
        adjusted=score-np.repeat(np.maximum.reduceat(score,self.starts),self.groups)
        exps=np.exp(adjusted)
        probability=exps/np.repeat(np.add.reduceat(exps,self.starts),self.groups)
        mass=np.repeat(self.mass,self.groups)
        grad=probability*mass-self.target
        hess=np.maximum(1e-8,2*probability*(1-probability)*mass)
        return grad,hess

def train_modes(training,other,modes,iterations):
    all_names=[c for c in training.columns if c not in BASE_EXCLUDE]
    targets=training['target'].to_numpy().astype(np.float32)
    tg=groups_of(training)
    expected=Metric(tg,targets)
    soft=targets/expected.iideal[expected.group]
    names_to_x={}
    outputs={}
    early_sel={}
    is_final=iterations is not None
    if not is_final:
        vg=groups_of(other)
        vy=other['target'].to_numpy().astype(np.float32)
        whole=Metric(vg,vy)
        day_masks=[other['day'].to_numpy()==d for d in (3,4)]
        day_metric=[Metric(groups_of(other.filter(pl.Series(mask))),vy[mask]) for mask in day_masks]
    for mode in modes:
        names=all_names
        if mode not in (BASELINE,'cross_text','query_softmax'):
            duplicate={
                'pctr_vs_min','pctr_vs_max','pctr_vs_median','pctr_vs_location','pctr_rel_max','pctr_vs_mean',
                'log_price_vs_min','log_price_vs_max','log_age_vs_min','log_age_vs_max',
                'weighted_hit_vs_min','partial_ratio_vs_min','pctr_vs_quintile',
                'user_item_hours_since_view','user_logcat_hours_since_view','group_price_min',
            }
            names=[n for n in names if n not in duplicate]
        matrix_key=tuple(names)
        if matrix_key not in names_to_x:
            names_to_x.clear()
            names_to_x[matrix_key]=(training.select(names).to_numpy(),other.select(names).to_numpy())
        x,xv=names_to_x[matrix_key]
        params=dict(objective='cross_entropy', metric='None',learning_rate=.075,num_leaves=47,
                    min_data_in_leaf=100,max_bin=127,feature_fraction=.85,verbosity=-1,num_threads=7,
                    seed=77,force_col_wise=True,max_cat_to_onehot=8,cat_smooth=20,
                    lambda_l2=3,bin_construct_sample_cnt=160000)
        if mode=='cross_text':
            params.update(learning_rate=.065,num_leaves=47,min_data_in_leaf=160,
                          feature_fraction=.8,bagging_fraction=.88,bagging_freq=1,seed=2027)
        if mode=='cross_compact':
            params.update(learning_rate=.065,num_leaves=31,min_data_in_leaf=190,
                          feature_fraction=.88,bagging_fraction=.9,bagging_freq=1,seed=72)
        if mode=='query_softmax':
            params.update(objective=QueryObjective(tg,soft),learning_rate=.09,num_leaves=39,
                          min_data_in_leaf=125,feature_fraction=.86,lambda_l2=4,seed=199)
        ds=lgb.Dataset(x,label=soft,feature_name=names,categorical_feature=['category','location_id'])
        n=iterations[mode] if is_final else (59 if mode==BASELINE else CHECKPOINTS[-1])
        print('training',mode,x.shape,n,flush=True)
        model=lgb.train(params,ds,num_boost_round=n)
        if is_final:
            outputs[mode]=model.predict(xv,num_threads=7,raw_score=True)
        else:
            best=(-1,None)
            pred=np.zeros(other.height)
            previous=0
            for until in ((59,) if mode==BASELINE else CHECKPOINTS):
                pred+=model.predict(xv,start_iteration=previous,num_iteration=until-previous,
                                    raw_score=True,num_threads=7)
                previous=until
                total=whole.score(pred)
                scores=[m.score(pred[mask]) for m,mask in zip(day_metric,day_masks)]
                print(mode,until,*[round(v,7) for v in [total,*scores]],flush=True)
                if total>best[0]:
                    best=total,until
                    outputs[mode]=pred.copy()
            early_sel[mode]=best[1]
        del ds,model
    return outputs,early_sel

def baseline():
    train,valid=read_data(False,False)
    preds,iters=train_modes(train,valid,[BASELINE],None)
    np.save('v2_original.npy',preds[BASELINE])

def selection():
    train,valid=read_data(False,True)
    preds,it=train_modes(train,valid,MODELS,None)
    preds[BASELINE]=np.load('v2_original.npy')
    choose(preds,it,valid)

def choose(preds,it,valid):
    original=preds[BASELINE]
    for alternative in ('symmetric','symmetric_text'):
        if Path(f'v2_{alternative}.npy').exists():
            preds[alternative]=np.load(f'v2_{alternative}.npy')
            it[alternative]=int(Path(f'v2_{alternative}_iterations.txt').read_text())
    predictions = pl.DataFrame(preds)
    predictions.write_parquet('v2_validation.parquet')
    whole=Metric(groups_of(valid),valid['target'].to_numpy().astype(np.float32))
    groups=groups_of(valid)
    from rank import normalized
    normal={k:normalized(p,groups) for k,p in preds.items()}
    base_score=whole.score(original)
    print('original validation',base_score,flush=True)
    candidates=[]
    def compare(weights):
        weights={k:float(v) for k,v in weights.items() if v}
        result=whole.score(sum(p*normal[m] for m,p in weights.items()))
        candidates.append((result,weights))
    names=list(preds)
    for i,first in enumerate(names):
        compare({first:1})
        for second in names[i+1:]:
            for w in (.25,.50,.75):
                compare({first:w,second:1-w})
    leaders=[next(iter(w)) for _,w in sorted(
        (x for x in candidates if len(x[1])==1),key=lambda x:x[0],reverse=True)]
    for size in (3,4,5):
        if len(leaders)<size:
            continue
        compare({m:1/size for m in leaders[:size]})
        compare({m:(.4 if i==0 else .6/(size-1)) for i,m in enumerate(leaders[:size])})
    print('leading candidates',sorted(candidates,key=lambda x:x[0],reverse=True)[:6],flush=True)
    result,weight=max(candidates,key=lambda x:x[0])
    improved=sum(p*normal[m] for m,p in weight.items())
    day_scores={}
    for day in (3,4):
        day_mask=valid['day'].to_numpy()==day
        part=valid.filter(pl.Series(day_mask))
        day_metric=Metric(groups_of(part),part['target'].to_numpy().astype(np.float32))
        day_scores[str(day)]=dict(groups=part['search_id'].n_unique(),
                                  original=day_metric.score(original[day_mask]),
                                  improved=day_metric.score(improved[day_mask]))
    cfg=dict(ndcg=result,baseline_ndcg=base_score,weights=weight,iters=it|{BASELINE:59},
             day_scores=day_scores)
    Path('v2_config.json').write_text(json.dumps(cfg,indent=2))
    print(cfg,flush=True)

def predict(cfg_path,output):
    cfg=json.loads(Path(cfg_path).read_text())
    needed=cfg['weights']
    modes=[mode for mode in MODELS if mode in needed]
    predictions={}
    if modes:
        train,valid=read_data(True,True)
        predictions.update(train_modes(train,valid,modes,cfg['iters'])[0])
        pairs=valid.select(KEYS)
        del train,valid
    if BASELINE in needed:
        train,valid=read_data(True,False)
        predictions.update(train_modes(train,valid,[BASELINE],cfg['iters'])[0])
        pairs=valid.select(KEYS)
        del train,valid
    for alternative in ('symmetric','symmetric_text'):
        if alternative in needed:
            from symmetric import fit_symmetric
            predictions[alternative]=fit_symmetric(final=True,iterations=cfg['iters'][alternative],
                                                   extra=alternative.endswith('_text'))
    if not (modes or BASELINE in needed):
        pairs=pl.read_parquet('test_features.parquet',columns=KEYS)
    scores=assemble(predictions,pairs,needed)
    assert np.isfinite(scores).all()
    sample=pl.read_csv('inputs/sample_submission.csv',schema_overrides={k:pl.String for k in KEYS}).select(KEYS)
    assert sample.height==pairs.height
    ranked=pairs.with_columns(pl.Series('score',scores))
    result=sample.join(ranked,on=KEYS,how='left',validate='1:1',maintain_order='left')
    assert result.height==sample.height and result['score'].null_count()==0
    result.write_csv(output,float_precision=12)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('step',choices=('baseline','select','predict'))
    p.add_argument('--config',default='v2_config.json')
    p.add_argument('--output',default='submission-v2.csv')
    a=p.parse_args()
    if a.step=='baseline':
        baseline()
    elif a.step=='select':
        selection()
    else:
        predict(a.config,a.output)
