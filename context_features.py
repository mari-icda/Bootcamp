"""Compare each listing with the other candidates returned for its query."""
from functools import lru_cache

import numpy as np
import polars as pl

from extra import token_model, stop
from prepare import token_re
from rank import groups_of

trans = str.maketrans(dict(zip('абвгдежзийклмнопрстуфхыэ', 'abvgdejziiklmnoprstufhie')) |
                      {'ц':'ts','ч':'ch','щ':'sch','ш':'sh','я':'ya','ю':'yu','ь':'','ъ':''})

@lru_cache(maxsize=200000)
def normalize(word):
    if word.isdecimal():
        return word.lstrip('0') or '0'
    return token_model(word).translate(trans)

def tokens(text):
    return [normalize(w) for w in token_re.findall((text or '').lower().replace('ё','е')) if w not in stop]

FEATURES = """
local_bm25 local_match_fraction local_idf_coverage local_rare_unmatched local_cosine
local_weighted_consensus local_consensus local_common_tokens local_max_sim local_top3_sim
local_pctr_affinity local_price_affinity local_price_difference local_cheaper_fraction
local_nearest_price_gap local_unusual local_match_count local_query_hit
local_query_recall local_query_precision local_number_match local_number_missing
local_code_conflict local_digit_ratio local_exact_phrase local_other_count local_rare_words
local_pctr_mean_gap local_near_duplicates local_text_length
""".split()

def text_group(query,titles,prices,pctr):
    q=tokens(query)
    title_tokens=[tokens(t) for t in titles]
    vocab=dict.fromkeys(q)
    for terms in title_tokens:
        vocab.update(dict.fromkeys(terms))
    vocab={w:i for i,w in enumerate(vocab)}
    n=len(titles)
    if not vocab:
        return np.zeros((n,len(FEATURES)),np.float32)
    mat=np.zeros((n,len(vocab)),np.float32)
    phrase=np.zeros(n)
    query_text=' '+' '.join(q)+' '
    for i,terms in enumerate(title_tokens):
        for t in terms:
            mat[i,vocab[t]]=1
        phrase[i]=bool(q and query_text in ' '+' '.join(terms)+' ')
    query_vec=np.array([w in q for w in vocab],np.float32)
    numbers=np.array([w.isdecimal() for w in vocab],np.float32)
    freq=mat.sum(axis=0)
    idf=np.log((n+1)/(freq+.5))
    count=mat.sum(axis=1)
    hit=mat@query_vec
    numeric=mat@(query_vec*numbers)
    missing=(query_vec*numbers).sum()-numeric
    num_count=mat@numbers
    other=mat@(1-query_vec)
    sqrt_freq=np.sqrt(freq/n)
    length=np.maximum(1,count)
    w=mat*(idf+.35)**.5
    w=w/np.maximum(.01,np.linalg.norm(w,axis=1))[:,None]
    sim=w@w.T
    np.fill_diagonal(sim,0)
    top=np.sort(sim,axis=1)[:,-3:]
    density=sim.sum(axis=1)
    affin=sim**3
    mass=affin.sum(axis=1)
    normal=affin/np.maximum(mass,.00001)[:,None]
    closest=sim.argmax(axis=1)
    weighted_hit=mat@(query_vec*idf)
    r=mat@(query_vec*(idf+.35))
    return np.column_stack((
        weighted_hit/(.25+.75*length/max(1,count.mean())),
        weighted_hit/np.maximum(.001,mat@idf),weighted_hit/max(.001,query_vec@idf),
        mat@((1-query_vec)*idf),r/np.sqrt(np.maximum(.001,(mat@(idf+.35))*(query_vec@(idf+.35)))),
        mat@sqrt_freq/length,density/n,mat@(freq>=.4*n),top[:,-1],top.mean(axis=1),
        normal@pctr,normal@prices, np.where(mass>0,prices-normal@prices,0),
        (normal*(prices[:,None]>prices[None,:])).sum(axis=1),
        np.where(mass>0,prices-prices[closest],0),
        (mat@idf)/length,hit,hit==query_vec.sum(),
        hit/max(1,query_vec.sum()),hit/length,numeric,missing,
        (num_count>numeric)&(missing>0),num_count/length,phrase,other,mat@(freq<=1),
        np.where(mass>0,pctr-normal@pctr,0),(sim>.79).sum(axis=1),count))

def build(name):
    data=pl.read_parquet(name+'_subset.parquet')
    query=data['query'].to_list()
    titles=data['title'].to_list()
    prices=np.log1p(data['price'].to_numpy().clip(0))
    pctr=data['pctr'].to_numpy()
    result=np.empty((data.height,len(FEATURES)),np.float32)
    start=0
    for i,size in enumerate(groups_of(data)):
        end=start+size
        result[start:end]=text_group(query[start],titles[start:end],prices[start:end],pctr[start:end])
        start=end
    print('created context features',name,flush=True)
    pl.DataFrame(result,schema=FEATURES).write_parquet(name+'_context.parquet')

if __name__=='__main__':
    for part in ('train','test'):
        build(part)
