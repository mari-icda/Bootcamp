from pathlib import Path
import sys

import lightgbm as lgb
import numpy as np
import polars as pl

DISCOUNT = 1 / np.log2(np.arange(2, 12))
KEYS = ['search_id','item_id']
BASE_EXCLUDE = ['search_id','item_id','query','title','day','target']
HISTORY_KEYS = [
    ('item', ['item_id'], 4),
    ('query_item', ['category','query','item_id'], 3),
    ('title', ['category','title'], 8),
    ('location_title', ['category','location_id','title'], 5),
    ('location_cat', ['location_id','category'], 70),
    ('query_location', ['category','query','location_id'], 30),
    ('query_cat', ['category','query'], 45),
]

class Metric:
    def __init__(self, groups, y):
        self.starts = np.r_[0, groups.cumsum()[:-1]]
        self.group = np.repeat(np.arange(len(groups), dtype=np.int32),groups)
        self.pos = np.arange(len(y),dtype=np.int32) - np.repeat(self.starts,groups)
        self.idx = np.flatnonzero(self.pos<10)
        self.disc = DISCOUNT[self.pos[self.idx]]
        self.y = y
        self.iideal = self.dcg(-y)
        self.nonzero = self.iideal>0

    def dcg(self, negative_score):
        order = np.lexsort((negative_score,self.group))
        return np.bincount(self.group[self.idx], weights=self.y[order[self.idx]]*self.disc,
                           minlength=len(self.starts))

    def score(self, score):
        dcg = self.dcg(-score)
        return (dcg[self.nonzero]/self.iideal[self.nonzero]).mean()

    def for_lgb(self, prediction, dataset):
        return 'real_ndcg', self.score(prediction), True

def groups_of(frame):
    ser = frame['search_id']
    start = np.r_[True, (ser[1:] != ser[:-1]).to_numpy()]
    return np.diff(np.r_[np.flatnonzero(start), frame.height]).astype(np.int32)

def read_split(final):
    raw = pl.read_parquet('train_features.parquet')
    if final:
        return raw, pl.read_parquet('test_features.parquet')
    return raw.filter(pl.col('day')<4),raw.filter(pl.col('day')==4)

def history_features(train, valid):
    fold = train['day'].to_numpy()
    y = train['target'].to_numpy().astype(np.float32)
    pctr = train['pctr'].to_numpy()
    train_cols, valid_cols = {}, {}
    for name, keys, prior in HISTORY_KEYS:
        train_key = train.select(pl.struct(keys).hash(seed=244)).to_series().to_numpy()
        valid_key = valid.select(pl.struct(keys).hash(seed=244)).to_series().to_numpy()
        _, code = np.unique(np.concatenate([train_key, valid_key]), return_inverse=True)
        tcode, vcode = code[:len(y)], code[len(y):]
        length = int(code.max()+1)
        total = np.bincount(tcode,minlength=length)
        hits = np.bincount(tcode,weights=(y>0),minlength=length)
        contacts = np.bincount(tcode,weights=(y==3),minlength=length)
        sum_pctr = np.bincount(tcode,weights=np.nan_to_num(pctr),minlength=length)
        sizes = np.empty(len(y),dtype=np.float32)
        history_hit = np.empty(len(y),dtype=np.float32)
        history_contact = np.empty(len(y),dtype=np.float32)
        history_pctr = np.empty(len(y),dtype=np.float32)
        for day in np.unique(fold):
            mask = fold == day
            same_code, same_y = tcode[mask], y[mask]
            counts = total[same_code] - np.bincount(same_code,minlength=length)[same_code]
            positives = hits[same_code] - np.bincount(same_code,weights=(same_y>0),minlength=length)[same_code]
            leads = contacts[same_code] - np.bincount(same_code,weights=(same_y==3),minlength=length)[same_code]
            p_sum = sum_pctr[same_code] - np.bincount(same_code,weights=np.nan_to_num(pctr[mask]),minlength=length)[same_code]
            sizes[mask] = counts
            history_hit[mask] = np.where(counts>0,(positives+prior*.019)/(counts+prior),np.nan)
            history_contact[mask] = np.where(counts>0,(leads+prior*.00048)/(counts+prior),np.nan)
            history_pctr[mask] = np.where(counts>0,p_sum/np.maximum(1,counts),np.nan)
        vcounts = total[vcode]
        train_cols[name+'_history_count'] = sizes / (len(np.unique(fold))-1)
        valid_cols[name+'_history_count'] = (vcounts / len(np.unique(fold))).astype(np.float32)
        train_cols[name+'_history_hit'] = history_hit
        valid_cols[name+'_history_hit'] = np.where(vcounts>0,(hits[vcode]+prior*.019)/(vcounts+prior),np.nan).astype(np.float32)
        train_cols[name+'_history_contact'] = history_contact
        valid_cols[name+'_history_contact'] = np.where(vcounts>0,(contacts[vcode]+prior*.00048)/(vcounts+prior),np.nan).astype(np.float32)
        train_cols[name+'_history_pctr'] = history_pctr
        valid_cols[name+'_history_pctr'] = np.where(vcounts>0,sum_pctr[vcode]/np.maximum(1,vcounts),np.nan).astype(np.float32)
    return pl.DataFrame(train_cols),pl.DataFrame(valid_cols)

def only_positive(frame):
    return frame.filter((pl.col('target')>0).any().over('search_id'))

def model_inputs(final):
    train, valid = read_split(final)
    extra_train,extra_valid = history_features(train,valid)
    train = only_positive(train.hstack(extra_train))
    valid = valid.hstack(extra_valid)
    if not final:
        valid = only_positive(valid)
    return train,valid

def fit_models(train,valid,final,cfg):
    feature_names = [c for c in train.columns if c not in BASE_EXCLUDE]
    x = train.select(feature_names).to_numpy()
    xv = valid.select(feature_names).to_numpy()
    y = train['target'].to_numpy().astype(np.float32)
    groups = groups_of(train)
    vg = groups_of(valid)
    ty = Metric(groups,y)
    if not final:
        vy = valid['target'].to_numpy().astype(np.float32)
        metric = Metric(vg,vy)
        print('baseline',metric.score(valid['pctr'].fill_null(-1).to_numpy()), 'groups',len(vg),flush=True)
    common = dict(learning_rate=.075, num_leaves=47, min_data_in_leaf=100, max_bin=127,
                  feature_fraction=.85, verbosity=-1, num_threads=8, seed=77, force_col_wise=True,
                  max_cat_to_onehot=8, cat_smooth=20, lambda_l2=3, metric='None',
                  bin_construct_sample_cnt=160000)
    predictions = {}
    iters = {}
    for mode in ('rank','cross'):
        if final and not cfg['weights'].get(mode):
            continue
        if mode=='rank':
            target = (y>0).astype(np.int8)+(y==3)
            params = dict(objective='lambdarank',label_gain=[0,1,3],lambdarank_truncation_level=12)
        else:
            target = y / ty.iideal[ty.group]
            params = dict(objective='cross_entropy',num_leaves=47)
        ds = lgb.Dataset(x,label=target,group=groups,feature_name=feature_names,
                         categorical_feature=['category','location_id'])
        options = {}
        if not final:
            vds = ds.create_valid(xv,label=(vy>0).astype(np.int8)+(vy==3),group=vg)
            options = dict(valid_sets=[vds],feval=metric.for_lgb,
                           callbacks=[lgb.early_stopping(35,verbose=True),lgb.log_evaluation(15)])
        print('fit',mode,len(y),len(xv),flush=True)
        limit = cfg['iters'][mode] if final else 375
        model = lgb.train(common|params,ds,num_boost_round=limit,**options)
        iters[mode] = model.current_iteration()
        predictions[mode] = model.predict(xv,raw_score=True)
        model.save_model('model_'+mode+('_final' if final else '_valid')+'.txt')
        if not final:
            print(mode,iters[mode],metric.score(predictions[mode]),flush=True)
        del ds,model,options
    return predictions,iters

def normalized(scores,groups):
    groups = groups.astype(np.int64)
    starts = np.r_[0,groups.cumsum()[:-1]]
    sums = np.add.reduceat(scores, starts)
    average = sums/groups
    m2 = np.add.reduceat(scores*scores, starts)/groups
    scale = np.sqrt(np.maximum(m2-average**2,1e-6))
    return (scores-np.repeat(average,groups))/np.repeat(scale,groups)

def assemble(predictions,valid,weights):
    groups = groups_of(valid)
    return sum(weight*normalized(predictions[name],groups) for name,weight in weights.items() if weight)

if __name__=='__main__':
    import json
    final = len(sys.argv)>1 and sys.argv[1]=='final'
    cfg = json.loads(Path('results.json').read_text()) if final else {}
    train,valid = model_inputs(final)
    print('frames ready',train.shape,valid.shape,flush=True)
    predictions,iters = fit_models(train,valid,final,cfg)
    del train
    predictions['pctr'] = valid['pctr'].fill_null(-1).to_numpy().astype(np.float64)
    if not final:
        candidates = []
        metric = Metric(groups_of(valid),valid['target'].to_numpy().astype(np.float32))
        for base in (0,.05,.10,.2,.35,.5):
            for fraction in (0,.2,.4,.55,.7,.85,1.):
                weights = dict(rank=(1-base)*fraction,cross=(1-base)*(1-fraction),pctr=base)
                result = metric.score(assemble(predictions,valid,weights))
                candidates.append((result,weights))
        result,weights = max(candidates,key=lambda p:p[0])
        print('best blend',result,weights,flush=True)
        Path('results.json').write_text(json.dumps(dict(iters=iters,weights=weights,ndcg=result)))
    else:
        if cfg['weights'].get('all'):
            predictions['all'] = np.load('all_final.npy')
        score = assemble(predictions,valid,cfg['weights'])
        assert np.isfinite(score).all()
        template = pl.read_csv('inputs/sample_submission.csv',schema_overrides={k:pl.String for k in KEYS})
        pairs = valid.select(KEYS)
        template = template.select(KEYS)
        assert template.height==pairs.height
        if not template.equals(pairs):
            template = template.join(pairs.with_columns(pl.Series('score',score)),on=KEYS,how='left',
                                     maintain_order='left',validate='1:1')
            assert template['score'].null_count()==0
        else:
            template = template.with_columns(pl.Series('score',score))
        assert template.select(pl.struct(KEYS).n_unique()).item()==template.height
        template.write_csv('submission.csv',float_precision=12)
        print('saved',template.shape,flush=True)
