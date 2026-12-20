import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from rank import KEYS,Metric,assemble,groups_of,normalized

def old_scores(frame,part):
    if part=='test':
        old=pl.read_csv('submission-v2.csv')
        assert old.select(KEYS).equals(frame.select(KEYS))
        return old['score'].to_numpy()
    cfg=json.loads(Path('v2_config.json').read_text())
    preds={k:v.to_numpy() for k,v in pl.read_parquet('v2_validation.parquet').to_dict().items()}
    preds['symmetric_text']=np.load('v2_symmetric_text.npy')
    return assemble(preds,frame,cfg['weights'])

def read_scores(part,models):
    data=pl.read_parquet(part+'_eval_v3.parquet',columns=KEYS+(['day','target'] if part=='train' else []))
    groups=groups_of(data)
    scores={'v2':normalized(old_scores(data,part),groups)}
    for model in models:
        scores[model]=normalized(np.load(f'{part}_{model}.npy'),groups)
    return data,scores

def evaluate(models):
    data,scores=read_scores('train',models)
    metric=Metric(groups_of(data),data['target'].to_numpy().astype(float))
    day=data['day'].to_numpy()[metric.starts]
    def by_group(pred):
        return metric.dcg(-pred)/metric.iideal
    old=by_group(scores['v2'])
    def report(label,pred):
        result=by_group(pred)
        delta=result-old
        print(label,*[f'{s:.7f}' for s in (result.mean(),result[day==3].mean(),result[day==4].mean(),
                        delta.mean(),delta.std()/np.sqrt(len(delta)))],flush=True)
    report('v2',scores['v2'])
    for name in models:
        report(name,scores[name])
        report(name+'_blend',scores[name]+scores['v2'])
    avg=sum(scores[k] for k in models)/len(models)
    for v2_weight in (0,.15,.25,.40,.5,.65,.8):
        report(f'v2={v2_weight:.2f}',(1-v2_weight)*avg+v2_weight*scores['v2'])

def predict():
    cfg=json.loads(Path('v3_config.json').read_text())
    data,scores=read_scores('test',cfg['iterations'])
    output=sum(w*scores[k] for k,w in cfg['weights'].items())
    assert np.isfinite(output).all()
    template=pl.read_csv('inputs/sample_submission.csv').select(KEYS)
    assert data.select(KEYS).equals(template)
    template.with_columns(pl.Series('score',output)).write_csv('submission-v3.csv',float_precision=12)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('part',choices=['train','test'])
    parser.add_argument('models',nargs='*')
    args=parser.parse_args()
    if args.part=='train':
        evaluate(args.models)
    else:
        predict()
