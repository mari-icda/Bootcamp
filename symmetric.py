import argparse
from pathlib import Path

from catboost import CatBoostClassifier
import numpy as np

from rank import BASE_EXCLUDE, Metric, groups_of
from version2 import read_data

def fit_symmetric(final=False,iterations=180,extra=False):
    train,valid=read_data(final,extra)
    names=[c for c in train.columns if c not in BASE_EXCLUDE]
    y=train['target'].to_numpy().astype(np.float32)
    groups=groups_of(train)
    target=Metric(groups,y)
    soft=y/target.iideal[target.group]
    x=train.select(names).to_numpy()
    xv=valid.select(names).to_numpy()
    model=CatBoostClassifier(iterations=iterations,loss_function='CrossEntropy',learning_rate=.15,depth=7,
                             l2_leaf_reg=6,random_seed=71,border_count=64,random_strength=.65,
                             thread_count=5,allow_writing_files=False,verbose=30)
    model.fit(x,soft)
    if final:
        return model.predict(xv,prediction_type='RawFormulaVal')
    metric=Metric(groups_of(valid),valid['target'].to_numpy().astype(np.float32))
    best=(-1,None,None)
    for i,pred in enumerate(model.staged_predict(xv,prediction_type='RawFormulaVal',eval_period=15),1):
        score=metric.score(pred)
        print('symmetric',i*15,score,flush=True)
        if score>best[0]:
            best=(score,i*15,pred)
    return best

if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--iterations',type=int,default=180)
    a.add_argument('--extra',action='store_true')
    cfg=a.parse_args()
    score,steps,pred=fit_symmetric(iterations=cfg.iterations,extra=cfg.extra)
    name='symmetric_text' if cfg.extra else 'symmetric'
    np.save(f'v2_{name}.npy',pred)
    Path(f'v2_{name}_iterations.txt').write_text(str(steps))
    print('symmetric best',score,steps,flush=True)
