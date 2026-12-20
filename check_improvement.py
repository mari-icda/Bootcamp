"""Compare the two submitted rankings on exactly the same held-out searches."""
import json
from pathlib import Path
import numpy as np
import polars as pl
from rank import Metric,groups_of
from combine import read_scores

config=json.loads(Path('v3_config.json').read_text())
frame,scores=read_scores('train',config['iterations'])
new=sum(scores[k]*weight for k,weight in config['weights'].items())
metric=Metric(groups_of(frame),frame['target'].to_numpy().astype(float))
old_score=metric.dcg(-scores['v2'])/metric.iideal
new_score=metric.dcg(-new)/metric.iideal
days=frame['day'].to_numpy()[metric.starts]
contacts=np.add.reduceat((metric.y==3).astype(int),metric.starts)>0
delta=new_score-old_score
for name,mask in [('all',days>=3),('day 3',days==3),('day 4',days==4),
                  ('contact',contacts),('open only',~contacts)]:
    print(name,mask.sum(),old_score[mask].mean(),new_score[mask].mean(),delta[mask].mean())
print('standard error of paired difference',delta.std(ddof=1)/np.sqrt(len(delta)))
