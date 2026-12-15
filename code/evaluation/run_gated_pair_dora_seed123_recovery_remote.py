"""Queue all 33 authorized pair fits; each launch requires train/eval memory receipts."""
from pathlib import Path
import os,sys,csv,json,hashlib,datetime,subprocess,time,traceback,copy
from runtime_device import device_id, interpreter
RUN=Path(__file__).resolve().parents[1];D=RUN/'prepared/training_design_attempt002';OUT=RUN/'outputs/pair_training_queue_attempt001';PY=interpreter();UUID=device_id()
def now():return datetime.datetime.now().astimezone().isoformat()
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
 return h.hexdigest()
def write(p,x):
 q=p.with_suffix('.tmp');q.write_text(json.dumps(x,indent=2,default=str)+'\n');q.replace(p)
def config(job):
 import yaml
 assert sha(D/'manifest.json')=='828defef50cbcc43b087d94b3caab10111b52f767f3cfe40d18de404c7b8166f';rows=list(csv.DictReader((D/'jobs.tsv').open(),delimiter='\t'));j=next(x for x in rows if x['job']==job);assert j['route']!='d01_ss';p=D/'configs'/(job+'.yaml');assert sha(p)==j['config_sha256'];cfg=yaml.safe_load(p.read_text());ref=yaml.safe_load((D/'configs'/(j['arm']+'_seed123.yaml')).read_text())
 def normalized(z):
  z=copy.deepcopy(z);seed=z['data'].pop('seed');z.pop('output_dir');teacher=RUN/'inputs/frozen_teacher_checkpoints'/('seed'+str(seed))/'best_ss_model.pt';assert z['pretrained_checkpoint']==str(teacher) and z['anti_forgetting']['teacher_checkpoint']==str(teacher);z['pretrained_checkpoint']='seed_specific_frozen_teacher';z['anti_forgetting']['teacher_checkpoint']='seed_specific_frozen_teacher';return z
 assert normalized(cfg)==normalized(ref),'Unprobed seed-specific config difference';return j,cfg
def gates(job):
 j,cfg=config(job);case=j['arm']+'_seed123';train=RUN/'outputs/pair_resource_probe_attempt003/cases'/case/'resource_receipt.json';evalp=RUN/'outputs/pair_evaluation_resource_probe_attempt001/cases'/case/'resource_receipt.json';bounds=RUN/'outputs/pair_batch_bounds_attempt001/receipt.json'
 for p in [train,evalp]:
  if not p.exists():return None
 t=json.loads(train.read_text());e=json.loads(evalp.read_text());b=json.loads(bounds.read_text());assert t['status']=='pass_actual_pair_training_steps_all_observed_sampler_corners' and e['status']=='pass_evaluation_shape_with_actual_resident_optimizer_state';assert not b['seed123_observed_training_probe_gaps']
 assert t['gpu_uuid']==e['gpu_uuid']==UUID and t['code_manifest_sha256']==e['code_manifest_sha256']==sha(D/'manifest.json');assert t['config_sha256']==e['config_sha256']==sha(D/'configs'/(case+'.yaml'));assert e['batch_bounds_receipt_sha256']==sha(bounds)
 for x in t['runs']:assert x['maximum_optimizer_step']>=2 and x['teacher_forward_calls']>=4 and x['metrics']['train_pcgrad_steps']>=4
 assert len(t['runs'])==4 and len(e['runs'])==1;assert e['runs'][0]['shape']['max_length']>=b['aggregate_bounds']['val']['2']['max_length'];assert e['runs'][0]['optimizer_states']>0
 return dict(training_probe=str(train),training_probe_sha256=sha(train),evaluation_probe=str(evalp),evaluation_probe_sha256=sha(evalp),batch_bounds=str(bounds),batch_bounds_sha256=sha(bounds),peak_reserved_bytes=max(x['peak_reserved_bytes'] for x in t['runs']+e['runs']))
def ready():
 terminal=RUN/'outputs/pair_evaluation_resource_probe_attempt001/receipt.json'
 if not terminal.exists():return False,dict(reason='waiting_for_evaluation_probe_manager_terminal_receipt')
 raw=subprocess.check_output(['nvidia-smi','--query-gpu=uuid,memory.free,memory.total','--format=csv,noheader,nounits'],text=True);free,total=next((int(b),int(c)) for a,b,c in (s.split(',') for s in raw.splitlines()) if a.strip()==UUID);peers=[]
 for line in subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,used_memory','--format=csv,noheader,nounits'],text=True).splitlines():
  uuid,pid,used=[v.strip() for v in line.split(',')]
  if uuid==UUID and int(pid)!=os.getpid():peers.append(dict(pid=int(pid),used_mib=int(used)))
 return free>=42*1024 and not peers,dict(free_mib=free,total_mib=total,peers=peers,evaluation_manager_status=json.loads(terminal.read_text())['status'])
def child(job):
 import torch
 j,cfg=config(job);gate=gates(job);assert gate is not None;assert ready()[0];dest=RETRY_RUN/job;assert not dest.exists()
 manifest=json.loads((D/'manifest.json').read_text())
 for x in manifest['code_files']:assert sha(D/'code/ss_prediction'/x['path'].replace(chr(92),'/'))==x['sha256']
 for x in csv.DictReader((RUN/'outputs/data_freeze_attempt002/inputs.tsv').open(),delimiter='\t'):
  if x['cohort']=='CATH':assert sha(x['frozen_path'])==x['sha256']
 teacher=Path(cfg['anti_forgetting']['teacher_checkpoint']);teacher_manifest=json.loads((RUN/'inputs/internal_paper_inference_attempt002/receipt.json').read_text());matches=[x['pretrained_checkpoint'] for x in teacher_manifest['jobs'] if x['pretrained_checkpoint'] and Path(x['pretrained_checkpoint']['frozen_path'])==teacher];assert matches and all(x['sha256']==sha(teacher) for x in matches)
 torch.set_num_threads(8);torch.cuda.set_device(0);assert os.environ['CUDA_VISIBLE_DEVICES']==UUID;torch.cuda.set_per_process_memory_fraction(.90,0);free,total=torch.cuda.mem_get_info();assert free>=42*1024**3;assert gate['peak_reserved_bytes']<.90*total
 cfg['output_dir']=str(dest);cfg['data']['num_workers']=0;sys.path.insert(0,str(D/'code'));from ss_prediction.train import SSTrainer
 start=now();t=SSTrainer(cfg,torch.device('cuda:0'));assert not t.external_test_specs and not t.external_test_loaders and t.external_test_loader is None
 b=json.loads((RUN/'outputs/pair_batch_bounds_attempt001/receipt.json').read_text());members=list(csv.DictReader((RUN/'outputs/data_freeze_attempt002/seed_membership.tsv').open(),delimiter='\t'))
 for split in ['train','val','test']:
  ds=getattr(t,split+'_loader').dataset;expected=sorted(int(x['source_row']) for x in members if x['route']==j['route'] and x['seed']==j['seed'] and x['split']==split);assert list(ds.indices)==expected;bound=next(x for x in b['split_cases'] if x['route']==j['route'] and str(x['seed'])==j['seed'] and x['split']==split);assert ds.split_fingerprint()==bound['split_fingerprint']
 bs=t.train_loader.batch_sampler;assert bs.pair_budget==1000000 and bs.max_batch_size==4;assert t.val_loader.batch_size==t.test_loader.batch_size==2
 write(dest/'followup_preflight.json',dict(start=start,pid=os.getpid(),job=job,gate=gate,config_sha256=j['config_sha256'],effective_config=t.config,split_fingerprints=t.split_fingerprints,gpu_uuid=UUID,allocator_fraction=.90,free_bytes_at_start=free,device_total_bytes=total,code_manifest_sha256=sha(D/'manifest.json'),runner_sha256=sha(__file__),teacher_sha256=sha(teacher),runtime_overrides=dict(num_workers=0,output_dir=str(dest)),selection='Per-seed validation only; internal test after selection; no external evaluation loader'))
 t.train();files=[dict(path=str(p),sha256=sha(p),bytes=p.stat().st_size) for p in dest.iterdir() if p.is_file() and p.suffix in ['.pt','.json','.yaml','.csv']];write(dest/'followup_completion.json',dict(start=start,end=now(),status='training_complete_pending_scientific_audit',job=job,files=files,peak_reserved_bytes=torch.cuda.max_memory_reserved(),preflight_sha256=sha(dest/'followup_preflight.json')))

RECOVERY=RUN/'docs/a4/A4_DoRA_all33_seed123_epoch2_OOM_recovery_attempt001/receipt.json'
RETRY=RUN/'outputs/A4_DoRA_all33_seed123_frozen_retry_attempt001'
RETRY_RUN=RUN/'training_pair_dora_retry_attempt001'
JOB='dora_i02_all33_seed123'


def recovery_preflight():
    proof=json.loads(RECOVERY.read_text())
    assert proof['status']=='DoRA_epoch2_OOM_terminal_and_epoch1_checkpoint_independently_verified'
    state=json.loads((OUT/'state.json').read_text())
    outcomes=json.loads((OUT/'progress.json').read_text())
    assert state['status']=='failed_requires_review' and state['job']==JOB
    assert state['pid']==proof['failed_queue_pid']
    assert outcomes[-1]['job']==JOB and outcomes[-1]['exit_code']!=0
    assert not any(Path('/proc',str(proof[k])).exists() for k in ('failed_child_pid','failed_queue_pid'))
    for artifact in proof['inputs']:
      p=Path(artifact['path'])
      assert p.is_file() and sha(p)==artifact['sha256']
    policy=json.loads((RUN/'EXECUTION_LOCATION_CURRENT.json').read_text())
    assert policy['goal_status']=='active' and policy['all_task_output_writes_server_only'] and not policy['result_downloads_allowed']
    assert not (RETRY_RUN/JOB).exists()
    assert not RETRY.exists()
    gate=gates(JOB)
    assert gate is not None
    accepted,resources=ready()
    return dict(at=now(),job=JOB,eligible=accepted,resources=resources,gate=gate,
                failed_attempt_preserved=True,mode='same_frozen_config_fresh_seed_in_isolated_run_directory',
                target=str(RETRY_RUN/JOB),original_worker_sha256=sha(Path(__file__).with_name('run_gated_pair_training_remote.py')))


def retry_main():
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--preflight',action='store_true')
    mode.add_argument('--run',action='store_true')
    mode.add_argument('--child',action='store_true')
    args=parser.parse_args()
    if args.child:
        launch=json.loads((RETRY/'launch.json').read_text())
        assert launch['job']==JOB and launch['eligible'] and launch['operator_pid']==os.getppid()
        return child(JOB)
    check=recovery_preflight()
    print(json.dumps(check,ensure_ascii=False),flush=True)
    if not check['eligible']:
        return 75
    if args.preflight:
        return 0
    RETRY.mkdir(exist_ok=False)
    write(RETRY/'launch.json',dict(check,operator_pid=os.getpid(),recovery_worker_sha256=sha(__file__)))
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=UUID,OMP_NUM_THREADS='8',OPENBLAS_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
    with (RETRY/(JOB+'.log')).open('xb') as stream:
        run=subprocess.run([PY,'-u','-B',__file__,'--child'],env=env,stdout=stream,stderr=subprocess.STDOUT)
    write(RETRY/'result.json',dict(at=now(),job=JOB,exit_code=run.returncode,
          status='fit_finished_pending_independent_acceptance' if run.returncode==0 else 'failed_requires_review',
          output_directory=str(RETRY_RUN/JOB)))
    return run.returncode


if __name__=='__main__' and not UUID: raise SystemExit('Set CUDA_VISIBLE_DEVICES to one assigned GPU before running')
if __name__=='__main__':
    raise SystemExit(retry_main())
