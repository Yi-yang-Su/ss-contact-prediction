"""Fresh authorized retries; preserve old fits and wait for an empty target GPU."""
from pathlib import Path
import os,sys,json,csv,hashlib,datetime,subprocess,time,traceback,importlib.util
sys.dont_write_bytecode=True
from runtime_device import device_id, interpreter
RUN=Path(__file__).resolve().parents[1];D=RUN/'prepared/training_design_attempt002';OUT=RUN/'outputs/additional_ss_training_queue_attempt002';DEST=RUN/'training_additional_ss_attempt002';OLD=RUN/'training_additional_ss_attempt001';PY=interpreter();UUID=device_id()
def now():return datetime.datetime.now().astimezone().isoformat()
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(4<<20),b''):h.update(b)
 return h.hexdigest()
def write(p,x):
 q=p.with_suffix(p.suffix+'.tmp');q.write_text(json.dumps(x,indent=2,default=str)+'\n');q.replace(p)
def base_module():
 p=RUN/'scripts/run_additional_ss_training_remote.py';assert sha(p)=='506d4223a98b7ec7eae88bff8c182f4c3fc5f7d98e34a8f1e2c5fac94871c2ad';spec=importlib.util.spec_from_file_location('original_queue',p);base=importlib.util.module_from_spec(spec);spec.loader.exec_module(base);base.UUID=UUID;base.PY=PY;return base
def controls():
 p=RUN/'outputs/training_rng_control_attempt001/receipt.json';c=json.loads(p.read_text());assert c['status']=='pass_CPU_epoch_boundary_rng_sidecar_control' and c['toy_epoch_boundary_exact_replay'];assert sha(RUN/'scripts/training_rng_receipt.py')==c['helper_sha256'];return sha(p)
def ready(base):
 ok,resource=base.ready();resource['recovery_policy']='Require original gates and no other compute process on A6000 at launch; preserve 45% cap and 26 GiB free gate. No external process is terminated.'
 return ok and not resource.get('peers'),resource
def child(job):
 import torch,yaml
 from training_rng_receipt import install,verify_roundtrip
 base=base_module();j,inputs,gate=base.verify(job);control_sha=controls();dest=DEST/job;assert not dest.exists()
 torch.set_num_threads(8);torch.cuda.set_device(0);torch.cuda.set_per_process_memory_fraction(.45,0);free,total=torch.cuda.mem_get_info();assert free>=26*1024**3 and ready(base)[0]
 gpu_control=verify_roundtrip('cuda:0');assert gpu_control['cuda_states']==1
 sys.path.insert(0,str(D/'code'));from ss_prediction.train import SSTrainer
 cfg=yaml.safe_load((D/'configs'/(job+'.yaml')).read_text());assert Path(cfg['output_dir'])==RUN/'training'/job;cfg['output_dir']=str(dest);cfg['data']['num_workers']=0;assert not cfg['data']['external_test_sets'] and cfg['data']['external_test_dir'] is None
 start=now();trainer=SSTrainer(cfg,torch.device('cuda:0'));members=list(csv.DictReader((RUN/'outputs/data_freeze_attempt002/seed_membership.tsv').open(),delimiter='\t'))
 probe=next(x for x in json.loads((RUN/'outputs/ss_additional_resource_probe_attempt001/receipt.json').read_text())['runs'] if x['case']==j['arm']+'_seed123')
 for split in ['train','val','test']:
  expected=sorted(int(x['source_row']) for x in members if x['route']==j['route'] and x['seed']==j['seed'] and x['split']==split);ds=getattr(trainer,split+'_loader').dataset;assert list(ds.indices)==expected;assert max(ds._lengths[i] for i in ds.indices)<=max(probe['lengths'])
 record=dict(start=start,pid=os.getpid(),job=job,gate_sha256=gate,inputs=inputs,config_sha256=j['config_sha256'],effective_config=trainer.config,split_fingerprints=trainer.split_fingerprints,exact_split_membership_match=True,gpu_uuid=UUID,gpu_name=torch.cuda.get_device_name(),memory_fraction_cap=.45,available_bytes_at_start=free,code_manifest_sha256=sha(D/'manifest.json'),runner_sha256=sha(Path(__file__)),rng_helper_sha256=sha(RUN/'scripts/training_rng_receipt.py'),rng_CPU_control_sha256=control_sha,rng_GPU_roundtrip_control=gpu_control,full_GPU_training_trajectory_replay=False,runtime_overrides={'data.num_workers':0,'output_dir':str(dest),'reason':'Same previous runtime overrides; new isolated destination and post-checkpoint RNG sidecar only.'},fresh_start=True,resumed=False,replaces_incomplete_fit=str(OLD/job) if (OLD/job).exists() else None,environment=dict(python=sys.version,torch=str(torch.__version__),cuda=torch.version.cuda),selection='Validation only; historical cohorts are post-selection evaluation only')
 write(dest/'followup_preflight.json',record);install(trainer,dest,{'job':job,'code_manifest_sha256':record['code_manifest_sha256'],'config_sha256':j['config_sha256'],'preflight_sha256':sha(dest/'followup_preflight.json')});trainer.train()
 files=[dict(path=str(p),sha256=sha(p),bytes=p.stat().st_size) for p in dest.iterdir() if p.is_file() and p.suffix in ['.json','.pt','.yaml','.csv','.bin']]
 write(dest/'followup_completion.json',dict(start=start,end=now(),status='training_completed_pending_scientific_audit',job=job,files=files,peak_reserved_bytes=torch.cuda.max_memory_reserved(),preflight_sha256=sha(dest/'followup_preflight.json'),fresh_start=True,resumed=False))
def main():
 base=base_module();controls();failure=json.loads((RUN/'outputs/additional_ss_failure_audit_attempt001/receipt.json').read_text());assert failure['status']=='confirmed_no_lstm_fit_OOM_stopped_exact_resume_not_certified'
 for pid in [failure['stopped_training_pid'],failure['stopped_queue_pid']]:assert not (Path('/proc')/str(pid)).exists()
 oldqueue=json.loads((RUN/'outputs/additional_ss_training_queue_attempt001/queue.json').read_text());all_jobs=oldqueue['jobs'];assert len(all_jobs)==18;inherited=[];pending=[];mapping={}
 for job in all_jobs:
  base.verify(job);completion=OLD/job/'followup_completion.json'
  if completion.exists():
   c=json.loads(completion.read_text());assert c['status']=='training_completed_pending_scientific_audit' and c['job']==job;inherited.append(dict(job=job,exit_code=0,status='inherited_completed_original_fit',completion_receipt=str(completion),completion_receipt_sha256=sha(completion)));mapping[job]=str(OLD/job)
  else:
   if (OLD/job).exists():assert job==failure['failed_job']
   assert not (DEST/job).exists();pending.append(job);mapping[job]=str(DEST/job)
 assert len(inherited)==1 and len(pending)==17 and pending[0]=='ss_no_lstm_seed123';OUT.mkdir(exist_ok=False)
 write(OUT/'queue.json',dict(at=now(),jobs=all_jobs,pending_jobs=pending,inherited_completed=inherited,job_output_directories=mapping,gpu_uuid=UUID,resource_policy='Require original gates plus no other GPU compute process at launch; 45% allocator cap; 26 GiB free. Fresh complete retry preserves frozen contract.',script_sha256=sha(Path(__file__)),rng_helper_sha256=sha(RUN/'scripts/training_rng_receipt.py'),failure_receipt_sha256=sha(RUN/'outputs/additional_ss_failure_audit_attempt001/receipt.json')))
 write(RUN/'outputs/ADDITIONAL_SS_RECOVERY_CURRENT_PHASE.json',dict(at=now(),status='recovery_queue_active_resource_gated',queue=str(OUT/'queue.json'),queue_sha256=sha(OUT/'queue.json'),state=str(OUT/'state.json'),job_output_directories=mapping,failed_original_retained=str(OLD/failure['failed_job']),failed_original_not_completed=True,resume_from_old_checkpoint=False))
 results=list(inherited)
 for job in pending:
  base.verify(job)
  while True:
   ok,resource=ready(base)
   if ok:break
   write(OUT/'state.json',dict(at=now(),status='waiting_for_exclusive_A6000_after_OOM_review',job=job,pid=os.getpid(),resource=resource,completed=len(results),total=len(all_jobs)));time.sleep(30)
  env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES=UUID,PYTHONDONTWRITEBYTECODE='1',TORCH_HOME=os.environ.get('TORCH_HOME',str(Path.home()/'.cache'/'torch')),XDG_CACHE_HOME=str(RUN/'cache'),TMPDIR=str(RUN/'tmp'))
  for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS']:env[k]='8'
  start=now();command=[PY,'-u',str(Path(__file__).resolve()),'--child',job]
  with (OUT/(job+'.log')).open('w') as log:
   p=subprocess.Popen(command,env=env,stdout=log,stderr=subprocess.STDOUT)
   while p.poll() is None:write(OUT/'state.json',dict(at=now(),status='training',job=job,pid=os.getpid(),child_pid=p.pid,completed=len(results),total=len(all_jobs),gpu_uuid=UUID,launch_resource=resource));time.sleep(30)
  results.append(dict(job=job,start=start,end=now(),exit_code=p.returncode,command=command));write(OUT/'progress.json',results)
  if p.returncode:write(OUT/'state.json',dict(at=now(),status='failed_requires_review',job=job,pid=os.getpid()));return
 write(OUT/'receipt.json',dict(at=now(),status='eighteen_training_jobs_completed_pending_scientific_audit',runs=results));write(OUT/'state.json',dict(at=now(),status='eighteen_training_jobs_completed_pending_scientific_audit',pid=os.getpid()))
if __name__=='__main__' and not UUID: raise SystemExit('Set CUDA_VISIBLE_DEVICES to one assigned GPU before running')
if __name__=='__main__':
 try:
  if len(sys.argv)>1:child(sys.argv[2])
  else:main()
 except Exception:traceback.print_exc();raise
