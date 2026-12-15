"""Verify a clean r17 replay independently of the rendering functions."""
from pathlib import Path
import argparse, csv, hashlib, json, math, statistics, zipfile
import pymupdf as pdf

root=Path(__file__).resolve().parents[2]
t=root/'tables/supplementary'
m=root/'tables/main'
v=root/'figures/values'

def rows(p):
    with p.open(encoding='utf8',newline='') as f:
        return list(csv.DictReader(f,delimiter='\t'))

def one(data,field,**criteria):
    r,=[r for r in data if all(r[k]==val for k,val in criteria.items())]
    return float(r[field])

def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_updated_figures():
    expected={}
    for q in rows(v/'PS5_values.tsv'):
        c=q['panel'].split()[0].lower()
        expected['A' if c=='pdb' else 'C',q['panel']+'/'+q['endpoint_or_stratum']]=(q['estimate'],q['lower_display'],q['upper_display'])
    inputs=root/'figures/inputs'
    for q in rows(next(inputs.glob('FigureS6_BD*'))):
        expected['B' if q['cohort'].startswith('pdb') else 'D',q['seed']+'/'+q['contrast']]=(q['point'],q['ci95_low'],q['ci95_high'])
    def audit(name,count):
        data=rows(v/(name+'_values.tsv'))
        assert len(data)==len(expected)==count
        for q in data:
            src=root/q['source_path']
            assert src.resolve().is_relative_to(root) and file_hash(src)==q['source_sha256']
            value=expected.pop((q['panel'],q['selector']))
            for i,col in enumerate(['value','interval_low','interval_high']):
                if value[i]=='':assert q[col]==''
                else:assert abs(float(q[col])-float(value[i]))<1e-12
        assert not expected
    audit('PSFixedAtlas',24)
    totals={}
    for q in rows(next(inputs.glob('FigureS9_current_absolute*'))):
        key='/'.join(q[k] for k in ['route','seed','mask','tolerance'])
        k=q['cohort'],q['route'],q['tolerance']
        num=2*int(q['matched_events'])
        den=int(q['truth_events'])+int(q['called_events'])
        assert abs(num/den-float(q['F1']))<1e-12
        if q['mask']=='three-route intersection':
            a,b=totals.get(k,(0,0))
            totals[k]=a+num,b+den
        expected['A' if k[0].startswith('pdb') else 'C',key]=(num/den,'','')
    for q in rows(next(inputs.glob('FigureS9_current_paired*'))):
        if (q['resampling_unit'],q['estimand'])!=('PDB_entry_accession','seed_pooled'):continue
        key='/'.join(q[k] for k in ['route_a','route_b','tolerance'])
        def score(r):
            a,b=totals[q['cohort'],q[r],q['tolerance']]
            return a/b
        d=score('route_a')-score('route_b')
        assert abs(d-float(q['paired_F1_difference']))<1e-12
        expected['B' if q['cohort'].startswith('pdb') else 'D',key]=(d,q['ci95_low'],q['ci95_high'])
    audit('PSEventAtlas',126)

def verify(out):
    check_updated_figures()
    if not __debug__:
        raise RuntimeError('Run without -O')
    f=out/'as_printed'
    with zipfile.ZipFile(t/'Additional_file_2_Supplementary_Tables.xlsx') as a, zipfile.ZipFile(out/'Additional_file_2_Supplementary_Tables.xlsx') as b:
        assert set(a.namelist())==set(b.namelist())
        for key in a.namelist():
            assert a.read(key)==b.read(key),key
    check=json.loads((root/'build/figure_readback.json').read_text())
    for rel,expected in check.items():
        with pdf.open(out/rel) as doc:
            assert len(doc)==1
            page=doc[0]
            pix=page.get_pixmap(matrix=pdf.Matrix(2,2))
            assert [pix.width,pix.height,hashlib.sha256(pix.samples).hexdigest()]==expected,rel
    counts=[]
    for path in sorted(v.glob('Fig[2-6]_*values.tsv')):
        result=f/path.name
        assert file_hash(path)==file_hash(result),path
        counts.append(len(rows(result)))
    assert counts==[104,211,54,69,144]
    data=rows(f/'Fig5_mechanism_sac3_values.tsv')
    main=rows(m/'main_contact_matched_summary.tsv')
    mech=rows(m/'mechanistic_decoupling_i01_i02_and_a4.tsv')
    ext=rows(next(t.glob('S6_block05_*.tsv')))
    summaries=[r for r in data if r['panel']=='A' and r['key'].endswith(' mean')]
    assert len(summaries)==12 and len({(r['series'],r['key']) for r in summaries})==12
    for r in summaries:
        label,dist,_=r['key'].split()
        cohort=label.lower()+'_timesplit_2025_02_nr25'
        prefix='dora_i02_all33_seed' if r['series'].startswith('All-33') else 'i02_plus_rel_dist_seed'
        common=dict(cohort=cohort,subset='common_369_or_2869',distance_range=dist)
        deltas=[]
        for seed in ('123','2024','3407'):
            model=prefix+seed
            a=one(mech,'value',model=model,task='Contact',endpoint='AP_grouped',**common) if seed=='123' else one(ext,dist+'_AP_grouped',job=model,seed=seed,cohort=cohort)
            b=one(main,'AP_grouped',model='next_p1_i02_contact_seed'+seed,seed_or_agg=seed,batch_size='1',result_kind='checkpoint_score',**common)
            assert abs(one(data,'value',panel='A',series=r['series'],key=f'{label} {dist} seed {seed}')-(a-b))<1e-13
            deltas.append(a-b)
        mean=statistics.mean(deltas)
        half=4.302652729696142*statistics.stdev(deltas)/math.sqrt(3)
        assert r['n']=='3'
        for col,expected in zip(['value','ci_low','ci_high'],[mean,mean-half,mean+half]):
            assert abs(float(r[col])-expected)<1e-12,(col,r['series'],r['key'])
    assert len([r for r in data if r['panel']=='A' and r['key'].endswith('seed 42')])==6
    for path in f.glob('*_values.tsv'):
        assert file_hash(v/path.name)==file_hash(path),path
    print(json.dumps(dict(plots_checked=len(check),source_rows=sum(counts),paired_intervals=len(summaries),
                          status='REPLAY_VERIFIED',S6_display_rows=24,S9_display_rows=126)))

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('output',type=Path)
    verify(parser.parse_args().output.resolve())
