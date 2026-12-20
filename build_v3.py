"""Create a compact feature table per split, reusing the v2 training protocol."""
import argparse
import numpy as np
import polars as pl
from version2 import read_data
from rank import KEYS

def extra_signals(frame):
    c=pl.col
    g='search_id'
    history=c('price_vs_user_logcat_median_7d')
    p=c('pctr')
    age=c('item_age_days')
    price=c('price')
    logprice=c('log_price')
    price_offset=logprice-logprice.median().over(g)
    pct_std=p.std().over(g).clip(.001)
    frame=frame.with_columns(
        history.abs().alias('history_distance'),
        price_offset.abs().alias('median_distance'),
        (price%1000).alias('price_remainder'),
        (price%100).alias('price_ending'),
        (price%10).alias('price_last_digit'),
        (price/(10.**price.clip(1).log10().floor())).alias('price_significand'),
        (logprice-logprice.mean().over(g)).alias('relative_price'),
        ((p-p.mean().over(g))/pct_std).alias('pctr_z'),
        ((p-p.max().over(g))/pct_std).alias('pctr_z_gap'),
        (p.rank(descending=True).over(g)).alias('pctr_absolute_rank'),
        (age.rank().over(g)).alias('age_absolute_rank'),
        (price.rank().over(g)).alias('price_absolute_rank'),
        (age%1).alias('age_fraction'),
        (age-age.min().over(g)).alias('age_since_newest'),
        (c('user_logcat_views_7d')-c('user_item_views_7d')).alias('other_views'),
        (c('user_item_hours_since_view')-c('user_logcat_hours_since_view')).alias('view_gap'),
        (c('user_item_views_7d')>0).mean().over(g).alias('seen_share'),
        (c('user_logcat_views_7d')-c('user_logcat_views_7d').max().over(g)).alias('history_cat_gap'),
        (c('user_logcat_hours_since_view')-c('user_logcat_hours_since_view').min().over(g)).alias('cat_time_gap'),
        (c('user_logcat_view_share_7d')-c('user_logcat_view_share_7d').mean().over(g)).alias('category_interest'),
        (c('group_location_count')/c('group_location_count').max().over(g)).alias('relative_location_share'),
        (c('local_price_difference').abs()).alias('local_price_abs_gap'),
        (c('local_query_recall')*p).alias('relevant_pctr'),
        (c('char_query_cover')*c('char_title_cover')).sqrt().alias('char_cosine'),
        (p/(c('price').clip(1).log1p())).alias('pctr_per_logprice'),
        (p*(1-c('log_price_rank')*.5)).alias('pctr_discounted_price'),
        (p*(1-c('log_age_rank')*.5)).alias('pctr_discounted_age'),
        (c('local_query_recall')==1).mean().over(g).alias('share_complete'),
        (p-p.median().over(g,'price')).alias('pctr_at_price'),
        (c('user_logcat_median_view_price_7d').clip(0).log1p()-logprice.median().over(g)).alias('user_price_vs_candidates'),
        (c('title').fill_null('').str.contains(r'(?i)ремонт|запчаст|разбор|чехол|стекло|аренд|доставк|прокат|выкуп|копия|муляж|коробк|обмен')).alias('title_accessory'),
        (c('title').fill_null('').str.contains(r'(?i)новы|идеал|оригинал|новая|новое|гарант|отличн')).alias('title_condition_positive'),
        (c('title').fill_null('').str.count_matches(r'[A-Za-z]')/c('title_chars').clip(1)).alias('latin_ratio'),
        (c('title').fill_null('').str.count_matches(r'\d')/c('title_chars').clip(1)).alias('digit_ratio'),
    )
    exprs=[]
    for name in ['history_distance','median_distance','local_price_difference','local_bm25',
                 'local_cosine','local_consensus','local_query_recall','char_cosine',
                 'local_query_precision','local_other_count','local_weighted_consensus',
                 'relevant_pctr','title_chars','token_set_ratio','price_vs_user_logcat_median_7d']:
        a=c(name)
        exprs.extend([(a-a.mean().over(g)).alias(name+'_centered'),
                      (a.rank().over(g)/c('group_size')).alias(name+'_fraction')])
    for key in ['local_query_hit','local_match_count','local_number_match','user_logcat_views_7d']:
        exprs.extend([(p.rank(descending=True).over(g,key)/pl.len().over(g,key)).alias(key+'_pctr_rank'),
                      (logprice-logprice.median().over(g,key)).alias(key+'_price_diff')])
    return frame.with_columns(exprs)

def prepare(split):
    tr,va=read_data(split=='test',True)
    for frame,part,day in [(tr,'train','fit'),(va,split,'eval')]:
        raw=pl.read_parquet(part+'_subset.parquet',columns=KEYS+['day'])
        ctx=pl.read_parquet(part+'_context.parquet')
        if split=='train':
            mask=raw['day']<3 if day=='fit' else raw['day']>=3
            ctx=ctx.filter(mask)
            raw=raw.filter(mask)
        assert raw.select(KEYS).equals(frame.select(KEYS))
        features=extra_signals(frame.hstack(ctx)).drop('title','query')
        features=features.with_columns(pl.exclude(KEYS+['day','target']).cast(pl.Float32))
        features.write_parquet(f'{split}_{day}_v3.parquet')
        print(split,day,features.shape,flush=True)
        del features
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('split',choices=['train','test'])
    prepare(parser.parse_args().split)
