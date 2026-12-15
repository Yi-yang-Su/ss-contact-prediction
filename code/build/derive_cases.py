"""Recompute CAMEO representatives and the paired No-CRF contrasts from the frozen tables."""
import csv, json, math, statistics
from pathlib import Path

root=Path(__file__).resolve().parents[2]
T=root/'tables/supplementary'
def read(path):
    with path.open(encoding='utf-8',newline='') as stream:
        return list(csv.DictReader(stream,delimiter='\t'))
def compute():
    seeds=['123','2024','3407']
    source=read(next(T.glob('S7_block02_*.tsv')))
    assert len(source)==len({(r['cohort'],r['target_id']) for r in source})==3238
    data=[]
    for i,r in enumerate(source,2):
        assert int(r['source_tsv_row_1based'])==i
        if r['cohort']!='cameo_timesplit_2025_02_nr25' or not 100<=int(r['length'])<=300:
            continue
        ds=[float(r['I02_Long_AP_grouped_seed'+s])-float(r['E11_Long_AP_grouped_seed'+s]) for s in seeds]
        assert all(map(math.isfinite,ds))
        data.append((statistics.mean(ds),r['target_id'],r['length'],ds))
    assert len(data)==1206
    data.sort()
    answer=[]
    for q,role in [(0.5,'median'),(0.1,'p10'),(0.9,'p90')]:
        idx=q*(len(data)-1)
        j=int(idx)
        v=data[j][0]+(idx-j)*(data[j+1][0]-data[j][0])
        mean,key,length,delta=min(data,key=lambda x:(abs(x[0]-v),x[1]))
        answer.append([key,'CAMEO_'+role,q,v,mean,length,*delta])
    labels=read(next(T.glob('S6_block03_*.tsv')))
    g={}
    for cohort in ('pdb','cameo'):
        def recall(model):
            hit,=[r for r in labels if r['model']==model and r['label']=='G' and
                  r['cohort']==cohort+'_timesplit_2025_02_nr25' and r['subset']=='common_369_or_2869']
            return float(hit['recall'])
        g[cohort]=statistics.mean(recall('ss_no_crf_seed'+s)-recall('reference_d01_ss_seed'+s) for s in seeds)
    assert [round(g[k],4) for k in ('pdb','cameo')]==[0.0919,0.1068]
    return answer,g

def main():
    import sys
    cases,g=compute()
    ref=root/'tables/main/C4_cameo_contact_case_selection.tsv'
    with ref.open() as f:
        head,*rr=csv.reader(f,delimiter='\t')
    for row,old in zip(cases,rr,strict=True):
        assert row[:2]==old[:2] and all(abs(float(x)-float(y))<1e-14 for x,y in zip(row[2:],old[2:],strict=True))
    with Path(sys.argv[1]).open('x',newline='') as f:
        csv.writer(f,delimiter='\t',lineterminator='\n').writerows([head,*cases])
    print(json.dumps(dict(selected=[r[0] for r in cases],no_crf_g_recall=g)))
if __name__=='__main__':
    main()
