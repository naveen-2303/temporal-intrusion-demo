"""Five flow-history features from the AutoPipeline notebook."""
import pandas as pd

def features(data):
    ts, src, dst, LABEL = "time", "source", "destination", "label"
    g=data[[ts,src,dst,LABEL,'_source_day']].copy()
    g['_parsed_time']=pd.to_datetime(g[ts],errors='coerce')
    valid=g.dropna(subset=['_parsed_time',src,dst]).sort_values('_parsed_time').copy()
    valid['src_prior_flows']=valid.groupby(src).cumcount()
    valid['dst_prior_flows']=valid.groupby(dst).cumcount()
    valid['pair_prior_flows']=valid.groupby([src,dst]).cumcount()
    valid['seconds_since_prev_src']=valid.groupby(src)['_parsed_time'].diff().dt.total_seconds().clip(lower=0)
    valid['seconds_since_prev_dst']=valid.groupby(dst)['_parsed_time'].diff().dt.total_seconds().clip(lower=0)
    return valid[["src_prior_flows","dst_prior_flows","pair_prior_flows","seconds_since_prev_src","seconds_since_prev_dst"]].reset_index(drop=True)
