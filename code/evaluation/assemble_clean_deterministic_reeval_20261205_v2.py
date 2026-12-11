"""Assemble the clean reevaluation tables from completed independent model-cell receipts."""
from argparse import ArgumentParser
from collections import Counter
from csv import DictReader, DictWriter
from datetime import datetime
from functools import lru_cache
import gzip
import io
import json
from math import fsum
import os
from pathlib import Path

import numpy as np
from compute_track_20261127_C2_paired_statistics import bootstrap_contact, bootstrap_ss, seed_interval, ss_matrix_scores
from compute_track_20261127_bind_C2_C3_frozen_cohort_membership_remote_v2 import MAIN, PUBLIC, QUARTERS
from replay_current_goal_with_A3_archived_common_support_remote import O, R, checked, dump, pin, read

OUT = O / 'clean_reeval_20261205'
GPU_DISPATCH = OUT / 'GPU_dispatch_attempt001'
COMPONENTS = O / 'ComputeTrack_20261127_C2_bootstrap_components_attempt001/receipt.json'
SEEDS = ('123','2024','3407')
ROUTES = {'D01':'next_p1_d01_ss_seed', 'E11':'next_p1_e11_joint_seed', 'I02':'next_p1_i02_contact_seed'}
SS_CORE = {'Q3':'Q3','Q5':'Q5','SS3_fixed_macro_F1':'SS3_F1','SS5_fixed_macro_F1':'SS5_F1'}
SS_METRICS = (*SS_CORE,'Qinf','Qseg','MCC','ECE','Brier','NLL','T_event_F1_d0','T_event_F1_d1','T_event_F1_d2')
CONTACT = ('AP_grouped','P_at_L','P_at_L2','P_at_L5')
REGIONS = ('Short','Medium','Long','All')
COMMON = 'common_369_or_2869'
BASE_FILTERS = ('original','A1_25pct_CATH','A1_25pct_AFDB','A1_25pct_union')
FILES = (
    'main_ss_matched_summary.tsv', 'main_ss_per_class_and_confusion.tsv',
    'main_contact_matched_summary.tsv', 'per_protein_contact_delta_i02_e11.tsv.gz',
    'mechanistic_decoupling_i01_i02_and_a4.tsv', 'quarterly_contact_delta_by_seed.tsv',
    'seed_by_dataset_heatmap_matrix.tsv', 'e11_batch1_vs_batch2_sensitivity.tsv',
    'a1_homology_filtered_summary.tsv',
)


def table(asset):
    path = checked(asset)
    opener = gzip.open if path.suffix=='.gz' else Path.open
    with opener(path,'rt',newline='') as f:
        return list(DictReader(f,delimiter='\t'))


def name_ref(assets, name):
    r, = [x for x in assets if Path(x['path']).name==name]
    return r


def write(path, lines):
    assert lines and not path.exists()
    columns = list(dict.fromkeys(k for row in lines for k in row))
    with path.open('xb') as f:
        out = gzip.GzipFile(filename='',fileobj=f,mode='wb',mtime=0) if path.suffix=='.gz' else f
        with io.TextIOWrapper(out,newline='',encoding='utf-8') as stream:
            w = DictWriter(stream,fieldnames=columns,delimiter='\t',lineterminator='\n')
            w.writeheader()
            w.writerows(lines)
    return pin(path)


def catalog(source):
    plan = read(source)
    assert plan['status']=='C2_all_290_inference_cells_independently_scored_before_aggregation'
    assert plan['models']==37 and plan['cells']==290
    model_receipts = plan['inputs'][1:]
    assert len(model_receipts)==37
    cases = {}
    core = {}
    for model_ref in model_receipts:
        m = read(model_ref)
        assert m['status']=='C2_model_cells_independently_scored'
        for control in m['outputs']:
            proof=read(control)
            assert proof['exact_integer_counts_checked'] and proof['maximum_abs_float_difference']<=1e-12
            assert proof['status']=='clean_GPU_prediction_cell_independent_metric_readback_verified'
            metric_ref=proof['inputs'][1]
            results=read(metric_ref)
            assert results['model']==m['model']==proof['model']
            raw=read(proof['inputs'][2])
            assert raw['GPU_inference'] and raw['runtime']['deterministic'] and not raw['runtime']['tf32']
            case=raw['scheduling_case']
            key=(case['model'],case['cohort'],case['batch_size'])
            assert key not in cases
            inputs={Path(x['path']).name:x for x in results['outputs']}
            cases[key]=dict(assets=inputs,validation=control,case=case,runtime=raw['runtime'])
            core[key]=dict(
                ss={x['subset']:x for x in table(inputs['ss_summary.tsv'])},
                contact={(x['subset'],x['distance_range']):x for x in table(inputs['contact_summary.tsv'])}
                        if 'contact_summary.tsv' in inputs else {},
                classes=table(inputs['ss_per_class_and_confusion.tsv']),
            )
    assert len(cases)==290 and len({x[0] for x in cases})==37
    return cases,core


def primary_summary(cases,core):
    ss, cls, contact = [],[],[]
    for key in sorted(cases):
        model, cohort, batch = key
        if cohort not in MAIN or batch!=1:
            continue
        slot = cases[key]
        device=slot['runtime']['visible_gpu']
        state=core[key]
        training_seed=model.rsplit('_seed',1)[-1] if '_seed' in model else '42'
        for row in state['ss'].values():
            ss.append(dict(**row,seed_or_agg=training_seed,result_kind='checkpoint_score',gpu_uuid=device,
                           review_sha256=slot['validation']['sha256']))
        cls.extend(dict(**row,gpu_uuid=device,review_sha256=slot['validation']['sha256']) for row in state['classes'])
        for row in state['contact'].values():
            contact.append(dict(**row,seed_or_agg=training_seed,result_kind='checkpoint_score',gpu_uuid=device,
                                review_sha256=slot['validation']['sha256']))
    return ss,cls,contact


def comparison_groups():
    return (
        ('E11_minus_D01',ROUTES['E11'],ROUTES['D01']),
        ('I02_minus_D01',ROUTES['I02'],ROUTES['D01']),
        ('I02_minus_E11',ROUTES['I02'],ROUTES['E11']),
        ('NoCRF_minus_refit_D01','ss_no_crf_seed','reference_d01_ss_seed'),
        ('Last5_minus_refit_D01','dora_d01_last5_seed','reference_d01_ss_seed'),
    )


def comparison_summary(cases,core,component_rows,membership):
    groups={(x['cohort'],x['target_id']):x['component'] for x in component_rows}
    meta={(x['cohort'],x['target_id']):x for x in membership}

    @lru_cache(maxsize=22)
    def residue(key):
        return {x['target_id']:json.loads(x['conf5']) for x in table(cases[key]['assets']['ss_per_target_counts.tsv.gz'])}

    @lru_cache(maxsize=12)
    def contact(key):
        return {(x['target_id'],x['distance_range']):x for x in table(cases[key]['assets']['contact_per_target.tsv.gz'])}

    ss_results,contact_results=[],[]
    for cohort in MAIN:
        for name,focal,reference in comparison_groups():
            variant = COMMON if name in ('E11_minus_D01','I02_minus_D01','I02_minus_E11') else 'original'
            differences={metric:[] for metric in SS_METRICS}
            for seed in SEEDS:
                pair = [(x+seed,cohort,1) for x in (focal,reference)]
                cell=[core[k]['ss'][variant] for k in pair]
                assert int(cell[0]['n_valid_residues'])==int(cell[1]['n_valid_residues'])
                assert int(cell[0]['n_targets'])==int(cell[1]['n_targets'])
                for metric in differences:
                    if all(x[metric] for x in cell):
                        differences[metric].append(float(cell[0][metric])-float(cell[1][metric]))
                left,right=map(residue,pair)
                common=sorted([i for i in left.keys() & right.keys()
                               if variant=='original' or meta[cohort,i]['pair_eligible']=='1'])
                assert len(common)==int(cell[0]['n_targets'])
                selected=[i for i in common if sum(map(sum,left[i]))>0]
                group={i:groups[cohort,i] for i in selected}
                for metric,key in SS_CORE.items():
                    f=bootstrap_ss([left[i] for i in selected],[right[i] for i in selected],selected,group,key)
                    assert abs(f['effect']-differences[metric][-1])<=1e-12
                    ss_results.append(dict(model=name,cohort=cohort,seed_or_agg=seed,subset=variant,
                            result_kind='fixed_checkpoint_paired_delta',metric=metric,**f))
            for metric, values in differences.items():
                if len(values)==3:
                    ss_results.append(dict(model=name,cohort=cohort,seed_or_agg='across_3_seeds',subset=variant,
                          result_kind='paired_seed_t',metric=metric,**seed_interval(values)))
        for region in REGIONS:
            values={metric:[] for metric in CONTACT}
            for seed in SEEDS:
                leftkey,rightkey=[(ROUTES[route]+seed,cohort,1) for route in ('I02','E11')]
                lk,rk=map(contact,[leftkey,rightkey])
                assert lk.keys()==rk.keys()
                selected=sorted(i for i,g in lk if g==region and lk[i,g]['AP_grouped'])
                assert all(bool(lk[k]['AP_grouped'])==bool(rk[k]['AP_grouped']) for k in lk)
                for metric in CONTACT:
                    effects=[float(lk[i,region][metric])-float(rk[i,region][metric]) for i in selected]
                    f=bootstrap_contact(effects, selected, {i:groups[cohort,i] for i in selected})
                    nominal=float(core[leftkey]['contact'][COMMON,region][metric])-float(core[rightkey]['contact'][COMMON,region][metric])
                    assert abs(f['effect']-nominal)<=1e-12
                    values[metric].append(nominal)
                    contact_results.append(dict(model='I02_minus_E11',cohort=cohort,seed_or_agg=seed,subset=COMMON,
                          distance_range=region,result_kind='fixed_checkpoint_paired_delta',metric=metric,**f))
            for metric,effects in values.items():
                contact_results.append(dict(model='I02_minus_E11',cohort=cohort,seed_or_agg='across_3_seeds',
                      subset=COMMON,distance_range=region,result_kind='paired_seed_t',metric=metric,**seed_interval(effects)))
    return ss_results,contact_results


def delta_proteins(cases):
    output=[]
    for cohort in MAIN:
        for seed in SEEDS:
            names=[(ROUTES[route]+seed,cohort,1) for route in ('E11','I02')]
            a,b=[{(x['target_id'],x['distance_range']):x for x in table(cases[key]['assets']['contact_per_target.tsv.gz'])}
                 for key in names]
            assert a.keys()==b.keys()
            for key,x in a.items():
                y=b[key]
                assert x['length']==y['length'] and x['n_coordinate_pairs']==y['n_coordinate_pairs']
                assert x['n_positive_pairs']==y['n_positive_pairs']
                nonempty=bool(x['AP_grouped'])
                assert nonempty==bool(y['AP_grouped'])
                diff=float(y['AP_grouped'])-float(x['AP_grouped']) if nonempty else None
                output.append(dict(cohort=cohort,protein_id=key[0],length=x['length'],seed=seed,range=key[1],
                      ap_e11=x['AP_grouped'],ap_i02=y['AP_grouped'],delta_i02_minus_e11=diff,
                      p_at_l_e11=x['P_at_L'],p_at_l_i02=y['P_at_L'],n_pos_pairs=x['n_positive_pairs'],
                      n_valid_pairs=x['n_coordinate_pairs']))
    assert len(output)==(369+2869)*3*4
    return output


def mechanism(core):
    output=[]
    for (name,cohort,batch), values in core.items():
        if cohort not in MAIN or batch!=1 or name.startswith('next_p1_'):
            continue
        x=values['ss'][COMMON]
        for key in SS_METRICS:
            output.append(dict(model=name,cohort=cohort,subset=COMMON,task='SS',endpoint=key,value=x[key],
                               n_targets=x['n_targets'],n_valid_residues=x['n_valid_residues']))
        for region in REGIONS:
            if (COMMON,region) not in values['contact']:
                continue
            y=values['contact'][COMMON,region]
            for metric in CONTACT:
                output.append(dict(model=name,cohort=cohort,subset=COMMON,task='Contact',distance_range=region,
                                   endpoint=metric,value=y[metric],n_targets=y['n_targets'],n_valid_pairs=y['n_valid_pairs']))
    assert len({row['model'] for row in output})==28
    for name in sorted({row['model'] for row in output}):
        if name.startswith('reference_') or name.startswith('next_i01_'):
            continue
        if name.startswith('next_i02_'):
            baseline='next_i01_contact_embedding_pair_res2d_triangle_c64_b4'
        elif name.startswith('constant_contact_weight_e11_joint_'):
            baseline='reference_e11_joint_seed123'
        elif name.startswith(('contact_', 'constant_contact_weight_i02_', 'dora_i02_', 'i02_plus_rel_dist_')):
            baseline='reference_i02_contact_seed123'
        else:
            baseline='reference_d01_ss_seed'+name.rsplit('_seed',1)[-1]
        for cohort in MAIN:
            left,right=[core[model,cohort,1] for model in (name,baseline)]
            x,y=[c['ss'][COMMON] for c in (left,right)]
            assert x['n_targets']==y['n_targets'] and x['n_valid_residues']==y['n_valid_residues']
            for endpoint in SS_METRICS:
                if x[endpoint] and y[endpoint]:
                    output.append(dict(model=name,reference_model=baseline,cohort=cohort,subset=COMMON,
                         task='SS_paired_delta',endpoint=endpoint,value=float(x[endpoint])-float(y[endpoint]),
                         n_targets=x['n_targets'],n_valid_residues=x['n_valid_residues']))
            for distance in REGIONS:
                if (COMMON,distance) not in left['contact']:
                    continue
                x,y=[c['contact'][COMMON,distance] for c in (left,right)]
                assert x['n_valid_pairs']==y['n_valid_pairs']
                for endpoint in CONTACT:
                    output.append(dict(model=name,reference_model=baseline,cohort=cohort,subset=COMMON,
                         task='Contact_paired_delta',distance_range=distance,endpoint=endpoint,
                         value=float(x[endpoint])-float(y[endpoint]),n_targets=x['n_targets'],n_valid_pairs=x['n_valid_pairs']))
    return output


def quarter_summary(core):
    output=[]
    for cohort in QUARTERS:
        for subset in ('original','strict_non_overlapping'):
            for metric,region in [('SS5_fixed_macro_F1',''),*((('AP_grouped',r) for r in REGIONS[:3]))]:
                differences=[]
                for seed in SEEDS:
                    cells=[core[ROUTES[r]+seed,cohort,1] for r in ('E11','I02')]
                    a,b=[x['contact'][subset,region] if region else x['ss'][subset] for x in cells]
                    assert a['n_targets']==b['n_targets']
                    effect=float(b[metric])-float(a[metric])
                    differences.append(effect)
                    output.append(dict(cohort=cohort,subset=subset,seed=seed,range=region,metric=metric,
                                       e11=a[metric],i02=b[metric],delta_i02_minus_e11=effect,n_targets=a['n_targets']))
                output.append(dict(cohort=cohort,subset=subset,seed='across_3_seeds',range=region,metric=metric,
                                   **seed_interval(differences)))
    return output


def heatmap(core):
    output=[]
    for cohort in (*MAIN,*PUBLIC):
        for seed in SEEDS:
            for route,prefix in ROUTES.items():
                k=(prefix+seed,cohort,1)
                part=COMMON if cohort in MAIN else 'original'
                v=core[k]
                ss=v['ss'][part]
                c=v['contact'].get((part,'Long'),{})
                output.append(dict(cohort=cohort,seed=seed,route=route,subset=part,SS5_F1=ss['SS5_fixed_macro_F1'],
                   n_Ss_targets=ss['n_targets'], n_ss_residues=ss['n_valid_residues'],
                   long_AP=c.get('AP_grouped'),n_contact_targets=c.get('n_valid_proteins')))
    return output


def batch_diagnostics(cases,core):
    output=[]
    for seed in SEEDS:
        model=ROUTES['E11']+seed
        a,b=[(model,MAIN[0],s) for s in (1,2)]
        ca,cb=[{(x['target_id'],x['distance_range']):x for x in table(cases[key]['assets']['contact_per_target.tsv.gz'])}
               for key in (a,b)]
        ss=[{x['target_id']:x for x in table(cases[key]['assets']['ss_per_target_counts.tsv.gz'])} for key in (a,b)]
        assert ca.keys()==cb.keys() and ss[0].keys()==ss[1].keys() and len(ss[0])==369
        changed=sum(x['observed_batch_max_length']!=ss[1][t]['observed_batch_max_length'] for t,x in ss[0].items())
        for region in REGIONS[:3]:
            values=[abs(float(cb[t,r]['AP_grouped'])-float(ca[t,r]['AP_grouped'])) for t,r in ca if r==region and ca[t,r]['AP_grouped']]
            x,y=[core[k]['contact']['original',region] for k in (a,b)]
            output.append(dict(seed=seed,metric='AP_grouped',range=region,n_targets=len(values),
                 batch1=x['AP_grouped'],batch2=y['AP_grouped'],batch2_minus_batch1=float(y['AP_grouped'])-float(x['AP_grouped']),
                 max_abs_target_difference=max(values),mean_abs_target_difference=fsum(values)/len(values),
                 targets_with_changed_batch_L=changed))
        x,y=[core[k]['ss']['original'] for k in (a,b)]
        per_target=[]
        for i in sorted(ss[0]):
            base,changed_t=[np.asarray(json.loads(s[i]['conf5'])) for s in ss]
            assert (base.sum(axis=1)==changed_t.sum(axis=1)).all()
            if base.sum():
                p,q=[float(ss_matrix_scores(m)['SS5_F1']) for m in (base,changed_t)]
                per_target.append(abs(q-p))
        output.append(dict(seed=seed,metric='SS5_fixed_macro_F1',range='',n_targets=x['n_targets'],
              batch1=x['SS5_fixed_macro_F1'],batch2=y['SS5_fixed_macro_F1'],
              batch2_minus_batch1=float(y['SS5_fixed_macro_F1'])-float(x['SS5_fixed_macro_F1']),
              max_abs_target_difference=max(per_target),mean_abs_target_difference=fsum(per_target)/len(per_target),
              targets_with_changed_batch_L=changed))
    return output


def a1_summary(core):
    output=[]
    for cohort in (*MAIN,*PUBLIC,*QUARTERS):
        for route,prefix in ROUTES.items():
            for seed in SEEDS:
                model=prefix+seed
                case=core[model,cohort,1]
                old=case['ss']['original']
                for subgroup in BASE_FILTERS:
                    new=case['ss'][subgroup]
                    for metric in ('Q3','SS5_fixed_macro_F1'):
                        output.append(dict(cohort=cohort,route=route,seed=seed,filter=subgroup,metric=metric,
                            original_targets=old['n_targets'],filtered_targets=new['n_targets'],
                            original_units=old['n_valid_residues'],filtered_units=new['n_valid_residues'],
                            original=old[metric],filtered=new[metric],delta=float(new[metric])-float(old[metric])))
                    if route=='D01':
                        continue
                    for metric,region in [('AP_grouped',r) for r in REGIONS[:3]]+[('P_at_L','Long')]:
                        a=case['contact']['original',region]
                        b=case['contact'][subgroup,region]
                        output.append(dict(cohort=cohort,route=route,seed=seed,filter=subgroup,metric=metric,range=region,
                             original_targets=a['n_targets'],filtered_targets=b['n_targets'],
                             original_units=a['n_valid_pairs'],filtered_units=b['n_valid_pairs'],
                             original=a[metric],filtered=b[metric],delta=float(b[metric])-float(a[metric])))
    return output


def run(output, authority):
    assert output.is_relative_to(OUT) and not output.exists() and os.environ['CUDA_VISIBLE_DEVICES']==''
    current=read(pin(O/'UNIFIED_CURRENT_PHASE.json'))['server_only_current']
    c3=current['current_C2_C3_frozen_21_cohort_membership_and_denominator_verified']
    roster_ref=name_ref(read(c3)['outputs'],'C2_C3_exact_target_memberships.tsv')
    comp=pin(COMPONENTS)
    groups=name_ref(read(comp)['outputs'],'C2_bootstrap_component_membership.tsv')
    source=pin(authority)
    cases,raw=catalog(source)
    ss,cla,contact=primary_summary(cases,raw)
    ss_comparison,contact_comparison=comparison_summary(cases,raw,table(groups),table(roster_ref))
    tables=(ss+ss_comparison,cla,contact+contact_comparison,delta_proteins(cases),mechanism(raw),
            quarter_summary(raw),heatmap(raw),batch_diagnostics(cases,raw),a1_summary(raw))
    output.mkdir(mode=0o700)
    receipts=[write(output/name,records) for name,records in zip(FILES,tables)]
    return dump(output/'receipt.json',dict(
        at_server=datetime.now().astimezone().isoformat(),status='C2_assembly_pending_independent_aggregate_readback_and_GPU_control',
        inputs=[pin(__file__),source,c3,roster_ref,comp,groups],outputs=receipts,
        row_counts={name:len(table) for name,table in zip(FILES,tables)},model_count=37, verified_GPU_cells=290,
        independent_final_aggregation_verification_pending=True, contact_control_54_closure='separate_receipt_required',
        scientific_acceptance='pending',C4_freeze=False,
    ))


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--authority',type=Path,default=GPU_DISPATCH/'receipt.json')
    cfg=parser.parse_args()
    print(run(cfg.output,cfg.authority),flush=True)
