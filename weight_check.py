import numpy as np
from combine import read_scores
from rank import Metric,groups_of
data,p=read_scores('train',['context','lexical','action'])
m=Metric(groups_of(data),data['target'].to_numpy().astype(float))
contact=np.add.reduceat((m.y==3).astype(int),m.starts)>0
day=data['day'].to_numpy()[m.starts]
results=[]
for a in range(2,6):
    for b in range(1,5):
        for c in range(1,5):
            d=10-a-b-c
            if d<=0:continue
            score=a*p['v2']+b*p['context']+c*p['lexical']+d*p['action']
            value=m.dcg(-score)/m.iideal
            results.append((value.mean(),value[contact].mean(),value[day==3].mean(),value[day==4].mean(),(a,b,c,d)))
print('best scores',sorted(results,reverse=True)[:4])
print('contact stable',sorted([row for row in results if row[1]>=.36375],reverse=True)[:4])
