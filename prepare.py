from functools import lru_cache
from collections import Counter
import math
import re

import numpy as np
import polars as pl
import Stemmer
from rapidfuzz import fuzz

stemmer = Stemmer.Stemmer('russian')
token_re = re.compile(r'[a-zа-я]+|\d+')
split_re = re.compile(r'[^0-9a-zа-я]+')
has_digit = re.compile(r'\d').search

@lru_cache(maxsize=200_000)
def stem(word):
    return stemmer.stemWord(word) if 'а' <= word[0] <= 'я' else word

def words(text):
    text = text.lower().replace('ё', 'е')
    return text, token_re.findall(text)

@lru_cache(maxsize=65_536)
def query_info(query):
    text, tokens = words(query)
    unique = set(tokens)
    return ' '.join(tokens), tokens, unique, {stem(w) for w in unique}, {w for w in unique if w.isdecimal()}

def frequencies(name):
    counts = Counter()
    for title in pl.read_parquet(name, columns=['title'])['title'].unique():
        if title:
            counts.update({stem(w) for w in token_re.findall(title.lower().replace('ё','е'))})
    return counts

def text_features(frame, idf):
    names = ('title_chars title_words query_chars query_words exact_hit exact_title_frac stem_hit stem_title_frac '
             'weighted_hit weighted_title_frac numbers_hit numbers_wrong numbers_in_query numbers_in_title '
             'query_in_title title_in_query sequence_ratio partial_ratio token_sort_ratio token_set_ratio '
             'prefix title_exclamation title_new title_original title_condition title_free title_masked '
             'title_shipping title_case_frac title_punct_frac').split()
    out = np.empty((frame.height, len(names)), np.float32)
    for i, (query, title) in enumerate(frame.select('query','title').iter_rows(buffer_size=8192)):
        q, qt, qs, qstem, qn = query_info(query or '')
        raw_title = title or ''
        raw, tt = words(raw_title)
        t = ' '.join(tt)
        ts = set(tt)
        tstem = {stem(w) for w in ts}
        tn = {w for w in ts if w.isdecimal()}
        common = ts & qs
        matched = tstem & qstem
        weight = sum(idf.get(w, 11) for w in matched)
        query_weight = sum(idf.get(w, 11) for w in qstem)
        title_weight = sum(idf.get(w, 11) for w in tstem)
        out[i] = (
            len(raw),len(tt),len(q),len(qt),
            len(common)/max(1,len(qs)),len(common)/max(1,len(ts)),
            len(matched)/max(1,len(qstem)),len(matched)/max(1,len(tstem)),
            weight/max(1,query_weight),weight/max(1,title_weight),
            len(qn & tn)/max(1,len(qn)),len(tn - qn) if qn else 0,len(qn),len(tn),
            bool(q and q in t),bool(t and t in q),fuzz.ratio(q,t),fuzz.partial_ratio(q,t),
            fuzz.token_sort_ratio(q,t),fuzz.token_set_ratio(q,t),
            bool(qt and tt and stem(qt[0]) == stem(tt[0])),
            raw.count('!'),bool({'нов','новый','новая','новое','новые','новая','новых'} & ts) or 'нов' in tstem,
            'оригинал' in tstem,'состоян' in tstem or 'идеальн' in tstem,
            'бесплатн' in tstem,'[скрыто]' in raw,'доставк' in tstem,
            sum(c.isupper() for c in raw_title)/max(1,len(raw_title)),
            sum(not c.isalnum() and not c.isspace() for c in raw_title)/max(1,len(raw_title))
        )
        if (i+1)%500000==0:
            print('text',i+1,flush=True)
    return pl.DataFrame(out, schema=names)

def frame_features(frame):
    c = pl.col
    grp = 'search_id'
    frame = frame.with_columns(
        c('price').clip(0).log1p().alias('log_price'),
        c('item_age_days').clip(0).log1p().alias('log_age'),
        c('user_logcat_median_view_price_7d').clip(0).log1p().alias('log_history_price'),
        c('user_item_hours_since_view').clip(0,168).alias('item_view_recency'),
        c('user_logcat_hours_since_view').clip(0,168).alias('category_view_recency'),
        (c('user_item_views_7d')/(1+c('user_logcat_views_7d'))).alias('item_user_view_share'),
        (c('price')%100==0).alias('price_round'),
        (c('price')<=1).alias('price_placeholder'),
        pl.len().over(grp).alias('group_size'),
        pl.len().over(grp,'location_id').alias('group_location_count'),
        pl.len().over(grp,'title').alias('group_title_count'),
        pl.len().over(grp,'price').alias('group_price_count'),
        c('location_id').n_unique().over(grp).alias('group_location_diversity'),
        c('user_item_views_7d').gt(0).sum().over(grp).alias('group_previously_viewed'),
        c('pctr').std().over(grp).alias('group_pctr_std'),
        c('log_price').std().over(grp).alias('group_price_std') if 'log_price' in frame.columns
        else c('price').clip(0).log1p().std().over(grp).alias('group_price_std'),
        c('price').min().over(grp).alias('group_price_min'),
        c('pctr').max().over(grp).alias('group_pctr_max'),
        (pl.len().over('item_id')/frame['day'].n_unique()).alias('item_views_per_day'),
        (pl.len().over('category','query','item_id')/frame['day'].n_unique()).alias('query_item_views_per_day'),
        (pl.len().over('category','title')/frame['day'].n_unique()).alias('category_title_views_per_day'),
        (pl.len().over('category','query')/frame['day'].n_unique()).alias('query_views_per_day'),
        (pl.len().over('category','title','location_id')/frame['day'].n_unique()).alias('location_title_views_per_day'),
    )
    exprs = []
    for name, descending in [('pctr',True),('log_price',False),('log_age',False),
                             ('weighted_hit',True),('partial_ratio',True),('user_item_views_7d',True),
                             ('group_location_count',True),('item_views_per_day',True),('numbers_hit',True)]:
        val = c(name)
        exprs.extend([
            (val.rank(method='average',descending=descending).over(grp)/c('group_size')).alias(name+'_rank'),
            (val-val.median().over(grp)).alias(name+'_vs_median'),
        ])
    for name in ['pctr','weighted_hit','partial_ratio','log_price','log_age']:
        val = c(name)
        exprs.extend([(val-val.max().over(grp)).alias(name+'_vs_max'),(val-val.min().over(grp)).alias(name+'_vs_min')])
    exprs.extend([
        (c('group_location_count')/c('group_size')).alias('group_location_share'),
        (c('log_price')-c('log_history_price')).alias('log_price_vs_history'),
        (c('pctr')-c('pctr').mean().over(grp,'location_id')).alias('pctr_vs_location'),
        (c('log_price')-c('log_price').median().over(grp,'location_id')).alias('price_vs_location'),
        (c('log_price')-c('log_price').median().over('category','location_id')).alias('price_vs_location_cat'),
        (c('log_price')-c('log_price').median().over('category')).alias('price_vs_category'),
        (c('log_age')-c('log_age').median().over('category')).alias('age_vs_category'),
        (c('pctr') / c('group_pctr_max').clip(1e-5)).alias('pctr_rel_max'),
        (c('pctr').round(4).n_unique().over(grp)/c('group_size')).alias('pctr_discreteness'),
    ])
    return frame.with_columns(exprs)

if __name__ == '__main__':
    counts = frequencies('train.parquet')
    idf = {word:math.log(1+1_700_000/(5+count)) for word,count in counts.items()}
    del counts
    for name in ('train','test'):
        data = pl.read_parquet(f'{name}.parquet')
        print(name, 'read', data.shape,flush=True)
        text = text_features(data,idf)
        print(name,'built text',flush=True)
        keep = ['search_id','item_id','query','title','day','target']
        data = frame_features(data.hstack(text))
        data = data.select(pl.col([n for n in keep if n in data.columns]),pl.exclude(keep).cast(pl.Float32))
        print(name,'built features',data.shape,flush=True)
        data.write_parquet(f'{name}_features.parquet')
        del data,text
