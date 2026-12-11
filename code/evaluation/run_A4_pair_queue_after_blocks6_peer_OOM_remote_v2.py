"""Resume the frozen A4 pair queue after the contact_blocks6 peer-memory failure."""
from argparse import ArgumentParser
from datetime import datetime
from pathlib import Path
from tempfile import NamedTemporaryFile
import fcntl
import hashlib
import json
import os
import re
import shutil
import subprocess
import time

import run_gated_pair_training_remote as baseline
import run_gated_pair_dora_seed123_recovery_remote as trainer
from replay_current_goal_with_A3_archived_common_support_remote import O, R, checked, dump, pin, read

if not hasattr(hashlib,'file_digest'):
    def file_digest(stream,algorithm):
        digest=hashlib.new(algorithm)
        for block in iter(lambda:stream.read(1024*1024),b''):
            digest.update(block)
        return digest
    hashlib.file_digest=file_digest


OLD=O/'pair_training_queue_continuation_attempt001'
ROOT=O/'A4_pair_queue_after_blocks6_peer_OOM_attempt002'
DEST=R/'training_pair_after_blocks6_peer_OOM_attempt002'
JOB='contact_blocks6_seed123'


def now():
    return datetime.now().astimezone().isoformat()


def write_state(value):
    p=ROOT/'state.json'
    with NamedTemporaryFile(mode='w',dir=ROOT,delete=False) as temp:
        q=Path(temp.name)
        json.dump(dict(at_server=now(),pid=os.getpid(),**value),temp,indent=2)
    os.replace(q,p)


def process_matches(pid,s):
    try:
        return s in (Path('/proc')/str(pid)/'cmdline').read_bytes()
    except OSError:
        return False


def policy():
    item=pin(R/'EXECUTION_LOCATION_CURRENT.json')
    data=read(item)
    assert data['goal_status']=='active' and data['all_task_output_writes_server_only']
    assert data['authorized_write_root']==str(R)
    assert not data['local_experiment_writes_allowed'] and not data['result_downloads_allowed']
    return item


def prior_failure():
    source=pin(OLD/'state.json')
    failure=read(source)
    assert failure['status']=='failed_requires_review' and failure['job']==JOB and failure['exit_code']==1
    assert not process_matches(failure['controller_pid'],b'run_gated_pair_queue_continuation_remote_v3.py')
    frozen=read(failure['plan'])
    assert len(frozen['jobs'])==33 and frozen['gpu_uuid']==baseline.UUID
    assert frozen['headroom_min_free_mib']==42*1024 and frozen['peers_allowed_at_launch']==0
    index=next(i for i,r in enumerate(frozen['jobs']) if r['job']==JOB)
    assert index==4
    completed=pin(OLD/'progress.json')
    ran=read(completed)
    assert [x['job'] for x in ran]==[x['job'] for x in frozen['jobs'][2:index]]
    for x in ran:
        success=read(x['outcome'])
        assert success['job']==x['job'] and success['status'].startswith('training_complete')
    prior=Path(frozen['jobs'][index]['destination'])
    cfg=pin(prior/'followup_preflight.json')
    prior_run=read(cfg)
    assert prior_run['job']==JOB and prior_run['config_sha256']==frozen['jobs'][index]['config']['sha256']
    assert not process_matches(prior_run['pid'],b'--child-job')
    assert not (prior/'followup_completion.json').exists() and not list(prior.glob('*.pt'))
    epochs=pin(prior/'training_log.jsonl')
    assert checked(epochs).stat().st_size==0
    selection=pin(prior/'selection_history.csv')
    assert checked(selection).read_bytes().count(b'\n')==1
    failure_log=pin(OLD/(JOB+'_dispatch_1.log'))
    with checked(failure_log).open('rb') as stream:
        stream.seek(max(0,stream.seek(0,2)-12000))
        tail=stream.read().decode(errors='replace')
    match=re.search(r'CUDA out of memory.*?Process (\d+) has ([\d.]+) GiB memory in use',tail)
    assert match and '79.94 MiB is free' in tail and float(match[2])>15
    return dict(inputs=[source,completed,cfg,epochs,selection,failure_log,failure['plan'],*[
        x['outcome'] for x in ran]],jobs=frozen['jobs'][index:],previous_committed_jobs=[x['job'] for x in ran],
        lost_steps_committed_epochs=0,other_process_pid_at_failure=int(match[1]),other_process_GiB_at_failure=float(match[2]))


def authority(board):
    freeze=read(board)
    assert freeze['inputs'][0]==pin(Path(__file__))
    for record in freeze['inputs'][1:]:
        checked(record)
    return freeze


def resource():
    okay, gpu=baseline.ready()
    mem=next(int(x.split()[1]) for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:'))
    cpus=len(os.sched_getaffinity(0))
    return okay and mem>48*1024**2 and cpus>=8 and os.getloadavg()[0]+8<cpus and shutil.disk_usage(R).free>20*1024**3, dict(
        gpu=gpu,available_memory_kib=mem,available_cpus=cpus,load_average=os.getloadavg()[0])


def confirm_job(entry):
    checked(entry['config'])
    candidate=baseline.gates(entry['job'])
    assert candidate is not None
    if entry['resource_probes']:
        assert candidate['peak_reserved_bytes']==entry['peak_reserved_bytes']
        for ref in entry['resource_probes']:checked(ref)
    return candidate


def child(name):
    freeze=authority(pin(ROOT/'plan.json'))
    gate=read(pin(ROOT/'state.json'))
    assert gate['status']=='running' and gate['job']==name and gate['pid']==os.getppid()
    entry,=[r for r in freeze['jobs'] if r['job']==name]
    confirm_job(entry)
    policy()
    good,_=resource()
    if not good:
        return 75
    assert not (DEST/name).exists() and os.environ['CUDA_VISIBLE_DEVICES']==baseline.UUID
    trainer.RETRY_RUN=DEST
    trainer.child(name)
    return 0


def run():
    policy()
    evidence=prior_failure()
    assert not ROOT.exists() and not DEST.exists()
    okay,obs=resource()
    assert okay,obs
    assert evidence['jobs'][0]['job']==JOB
    confirm_job(evidence['jobs'][0])
    ROOT.mkdir(mode=0o700)
    DEST.mkdir(mode=0o700)
    hashes=[pin(Path(__file__)),pin(Path(baseline.__file__)),pin(Path(trainer.__file__)),*evidence['inputs']]
    plan=dump(ROOT/'plan.json',dict(at_server=now(),**dict(evidence,inputs=hashes),resource_at_freeze=obs,
        gpu_uuid=baseline.UUID,queue_scope='all remaining jobs in frozen order',
        incomplete_restart_scope='one failed job before its first committed epoch'))
    done=[]
    cpus=dict(os.environ,CUDA_VISIBLE_DEVICES=baseline.UUID,OMP_NUM_THREADS='8',OPENBLAS_NUM_THREADS='1',
              MKL_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
    for entry in authority(plan)['jobs']:
        name=entry['job']
        confirm_job(entry)
        assert not (DEST/name).exists() and not (Path(entry['destination'])/'followup_completion.json').exists()
        for attempt in range(1,1000):
            while True:
                policy()
                good,info=resource()
                if good:break
                write_state(dict(status='waiting_for_original_exclusive_L40_and_CPU_gate',job=name,plan=plan,resources=info))
                time.sleep(30)
            write_state(dict(status='running',job=name,attempt=attempt,plan=plan,resources=info))
            log=ROOT/f'{name}_dispatch_{attempt}.log'
            start=now()
            with log.open('xb') as stream:
                command=[baseline.PY,'-B','-u',str(Path(__file__).resolve()),'--child-job',name]
                call=subprocess.run(command,env=cpus,cwd=R,stdout=stream,stderr=subprocess.STDOUT)
            if call.returncode==75 and not (DEST/name).exists():
                time.sleep(30)
                continue
            terminal=dict(job=name,at_server=now(),start_at_server=start,exit_code=call.returncode,
                          command=command,log=pin(log),plan=plan)
            if call.returncode:
                dump(ROOT/f'{name}_terminal_failure.json',terminal)
                write_state(dict(status='failed_requires_review',job=name,exit_code=call.returncode,plan=plan))
                return call.returncode
            q=pin(DEST/name/'followup_completion.json')
            native=read(q)
            assert native['job']==name and native['status'].startswith('training_complete')
            done.append(dump(ROOT/f'{name}_terminal_success.json',dict(terminal,outcome=q)))
            break
        else:
            raise AssertionError('L40 resource acquisition attempts exhausted')
    dump(ROOT/'receipt.json',dict(at_server=now(),plan=plan,outputs=done,status='all_remaining_pair_fits_terminal_pending_independent_verification'))
    write_state(dict(status='all_remaining_pair_fits_terminal_pending_independent_verification',plan=plan))
    return 0


def main():
    p=ArgumentParser(description=__doc__)
    g=p.add_mutually_exclusive_group(required=True)
    g.add_argument('--check',action='store_true')
    g.add_argument('--run',action='store_true')
    g.add_argument('--child-job')
    x=p.parse_args()
    if x.child_job:
        return child(x.child_job)
    if x.check:
        scope=policy()
        e=prior_failure()
        good, info=resource()
        confirm_job(e['jobs'][0])
        print(json.dumps(dict(at_server=now(),ready=good and not ROOT.exists() and not DEST.exists(),
            remaining=len(e['jobs']),first_job=e['jobs'][0]['job'],policy=scope,resources=info,
            failure_peer_GiB=e['other_process_GiB_at_failure'],completed_validation_epochs=0,inputs=e['inputs'])))
        return 0
    with (O/'.A4_contact_pair_recovery_L40.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        return run()


if __name__=='__main__':
    raise SystemExit(main())
