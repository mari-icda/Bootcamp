from collections import Counter
from functools import lru_cache
import math
import re

import numpy as np
import polars as pl
from rapidfuzz.distance import Levenshtein
from prepare import query_info, stem, token_re, words

words_and_codes = re.compile(r'[a-zа-я\d]+')
latin_lookalikes = str.maketrans('авекмнорстух', 'abekmhopctyx')
examples = {'айфон':'iphone','самсунг':'samsung','сяоми':'xiaomi','ксиаоми':'xiaomi',
            'ноут':'ноутбук','велик':'велосипед','пс':'ps','плейстейшен':'playstation',
            'плейстейшн':'playstation','айпад':'ipad','хуавей':'huawei','хонор':'honor'}
stop = {'и','в','на','для','от','из','с','по','у','а','до','к','за','под','о','или'}

@lru_cache(maxsize=200_000)
def token_model(word):
    if word in examples:
        return examples[word]
    if any(c.isascii() and c.isalpha() for c in word):
        return word.translate(latin_lookalikes)
    return stem(word)

def chars3(text):
    padded = ' ' + text + ' '
    return {padded[i:i+3] for i in range(len(padded)-2)}

@lru_cache(maxsize=65_536)
def qinfo(query):
    text, qtok = words(query)
    highlighted = [token_model(x) for x in qtok if x not in stop]
    qcodes = {t.translate(latin_lookalikes) for t in words_and_codes.findall(text)
              if any(c.isdecimal() for c in t) and any(c.isalpha() for c in t)}
    seq = tuple(qtok)
    return seq,highlighted,qcodes,chars3(' '.join(seq))

names = ('char_query_cover char_title_cover code_cover code_conflict all_numbers exact_number_overlap '
         'token_fuzzy_cover token_fuzzy_weak token_fuzzy_first token_fuzzy_last fuzzy_unmatched '
         'prefix_cover bigram_cover ordered_cover word_jaccard title_keyword_ratio '
         'number_overlap_count title_brand_match query_starts_title title_specificity').split()

def richer_text(frame,rarity):
    out=np.empty((frame.height,len(names)),np.float32)
    for i,(q,t) in enumerate(frame.select('query','title').iter_rows(buffer_size=8192)):
        seq,qwords,qcodes,qchars=qinfo(q or '')
        raw,twords=words(t or '')
        tmodels=[token_model(w) for w in twords]
        targets=set(tmodels)
        tchars=chars3(' '.join(twords))
        shared_chars=len(qchars & tchars)
        tcodes={token.translate(latin_lookalikes) for token in words_and_codes.findall(raw)
                if any(c.isdecimal() for c in token) and any(c.isalpha() for c in token)}
        qn={w for w in seq if w.isdecimal()}
        tn={w for w in twords if w.isdecimal()}
        fuzzy=[]
        for w in qwords:
            if w in targets:
                fuzzy.append(1.)
            elif len(w)<3 or w.isdecimal():
                fuzzy.append(0.)
            else:
                fuzzy.append(max((Levenshtein.normalized_similarity(w,v,score_cutoff=.55)
                                  for v in targets if abs(len(v)-len(w))<=max(2,len(w)//3)
                                  and not v.isdecimal()), default=0.))
        mass=[rarity.get(w,11.) for w in qwords]
        matches=targets.intersection(qwords)
        ordered=0
        for w in tmodels:
            if ordered<len(qwords) and w==qwords[ordered]:
                ordered+=1
        t_bigrams=set(zip(tmodels,tmodels[1:]))
        out[i]=(
            shared_chars/max(1,len(qchars)),shared_chars/max(1,len(tchars)),
            len(qcodes & tcodes)/max(1,len(qcodes)),len(tcodes-qcodes) if qcodes else 0,
            bool(qn and qn<=tn),len(qn & tn)/max(1,len(qn)), sum(v*m for v,m in zip(fuzzy,mass))/max(1,sum(mass)),
            min(fuzzy,default=0.),fuzzy[0] if fuzzy else 0.,fuzzy[-1] if fuzzy else 0.,
            sum(v<.7 for v in fuzzy),sum(any(w.startswith(v) or v.startswith(w) for v in targets
                                           if len(v)>=3) for w in qwords if len(w)>=3)/max(1,len(qwords)),
            sum(pair in t_bigrams for pair in zip(qwords,qwords[1:]))/max(1,len(qwords)-1),
            ordered/max(1,len(qwords)),len(matches)/max(1,len(targets.union(qwords))),
            len(matches)/max(1,len(targets)),len(qn & tn),
            bool(qwords and tmodels and qwords[0]==tmodels[0]),
            bool(qwords and tmodels[:len(qwords)]==qwords),
            sum(rarity.get(w,11.) for w in targets)/max(1,len(targets)))
        if (i+1)%500000==0:
            print('extra text',i+1,flush=True)
    df=pl.DataFrame(out,schema=names)
    x=frame.select('search_id','day','category','pctr','price','item_age_days','user_item_views_7d','location_id').hstack(df)
    c=pl.col
    group='search_id'
    more=[
        c('pctr').skew().over(group).alias('pctr_skew'),
        c('pctr').kurtosis().over(group).alias('pctr_kurtosis'),
        ((c('price').clip(0).log1p()-c('price').clip(0).log1p().mean().over(group))/
         c('price').clip(0).log1p().std().over(group).clip(.02)).alias('price_z'),
        (c('price') == c('price').median().over(group)).alias('at_median_price'),
        (c('pctr') >= c('pctr').quantile(.8).over(group)).alias('pctr_top_quintile'),
        (c('item_age_days') <= c('item_age_days').quantile(.2).over(group)).alias('age_bottom_quintile'),
        (c('pctr')-c('pctr').quantile(.8).over(group)).alias('pctr_vs_quintile'),
        (c('pctr')-c('pctr').mean().over(group)).alias('pctr_vs_mean'),
        c('pctr').log1p().mean().over(group).alias('pctr_group_mean'),
        (c('pctr')<=0).mean().over(group).alias('pctr_group_zero_share'),
    ]
    for k in ('char_query_cover','char_title_cover','token_fuzzy_cover','ordered_cover','word_jaccard'):
        more.extend([
            (c(k).rank(method='average',descending=True).over(group)/pl.len().over(group)).alias(k+'_group_rank'),
            (c(k)-c(k).max().over(group)).alias(k+'_group_max_gap'),
        ])
    return df.hstack(x.select(more).cast(pl.Float32))

if __name__=='__main__':
    counts=Counter()
    for title in pl.read_parquet('train.parquet',columns=['title'])['title'].unique():
        if title:
            counts.update({token_model(w) for w in token_re.findall(title.lower().replace('ё','е'))})
    idf={w:math.log(1+1_700_000/(5+n)) for w,n in counts.items()}
    for dataset in ('train','test'):
        raw=pl.read_parquet(dataset+'.parquet')
        richer_text(raw,idf).write_parquet(dataset+'_extra.parquet')
        print('extra done',dataset,flush=True)
