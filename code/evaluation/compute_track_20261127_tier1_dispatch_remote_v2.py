
"""Switch the original A4 queues at a native fit boundary to the approved Tier 1 order."""
from argparse import ArgumentParser
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import run_additional_ss_recovery_remote as ss
import run_A4_pair_queue_after_blocks6_peer_OOM_remote_v2 as pair
from replay_current_goal_with_A3_archived_common_support_remote import O, R, checked, dump, pin, read

TRACK = 'current_authorized_compute_track_20261127'
PREFLIGHT = 'current_A4_compute_track_tier1_successor_CPU_preflight_verified'
WORK = O/'ComputeTrack_20261127_tier1_dispatch_attempt001'
from runtime_device import device_id, interpreter
PYTHON = interpreter()
LANES = {
    'A6000': ('ss_no_aux_focal_seed123', 'training_additional_ss_attempt002', ss.UUID),
    'L40': ('contact_triangle_lite_seed123', 'training_pair_after_blocks6_peer_OOM_attempt002', pair.baseline.UUID),
}
WAITERS = {
    3997942: 'a4_schedule_registered_contact_recovery_successor_remote.py',
    317001: 'a4_wait_for_admitted_variant_contact_cells_remote.py',
    1811808: 'a4_dispatch_four_ready_contact_cohorts_remote_v2.py',
    997047: 'a4_dispatch_existing_A6000_contact_control_remote.py',
}


def now():
    return datetime.now().astimezone().isoformat()


def process(pid):
    path = Path('/proc')/str(pid)
    try:
        stat = (path/'stat').read_text().rsplit(') ', 1)[1].split()
        argv = (path/'cmdline').read_bytes().decode().strip('\0').split('\0')
        status = dict(l.split(':', 1) for l in (path/'status').read_text().splitlines())
        children = list(map(int, (path/'task'/str(pid)/'children').read_text().split()))
    except FileNotFoundError:
        return None
    return dict(pid=pid, ppid=int(stat[1]), ticks=int(stat[19]), state=stat[0],
                wait_status=int(stat[49]), argv=argv, children=children,
                uid=int(status['Uid'].split()[0]),
                SIGTERM_default_and_unblocked=not any(
                    int(status[k].strip(), 16) & (1 << (signal.SIGTERM-1))
                    for k in ('SigBlk','SigCgt','SigIgn')))


def same(identity, actual):
    return actual is not None and all(actual[k] == identity[k] for k in ('pid','ticks','uid','argv'))


def gpu_rows():
    cmd = ['nvidia-smi','--query-compute-apps=pid,gpu_uuid,used_memory','--format=csv,noheader,nounits']
    output = subprocess.check_output(cmd, text=True)
    return [dict(pid=int(pid),gpu=gpu.strip(),mib=int(mib)) for pid,gpu,mib in (line.split(',') for line in output.splitlines())]


def timeboxed(predicate, seconds=12, interval=.1):
    end = time.monotonic()+seconds
    while time.monotonic()<end:
        value=predicate()
        if value:
            return value
        time.sleep(interval)
    raise TimeoutError('process state transition was not observed')


def current():
    active = read(pin(O/'UNIFIED_CURRENT_PHASE.json'))['server_only_current']
    approval, preflight = active[TRACK], active[PREFLIGHT]
    decision, prior = read(approval), read(preflight)
    assert decision['plan']['sha256']=='c14072b77f08103ca35761cc5fcc156ed2948a9bb1e352dd06787682755bec5e'
    checked(decision['plan'])
    pair.policy()
    assert approval in prior['inputs'] and len(prior['explicit_tier1_queue_plan'])==9
    return approval, preflight, decision, prior


def latch_inputs():
    approval, preflight, decision, prior = current()
    busy=gpu_rows()
    captures={}
    for lane,(job,run,device) in LANES.items():
        recorded=decision['current_native_processes'][job]
        parent, child = [process(recorded[x]['pid']) for x in ('controller','child')]
        for actual,name in ((parent,'controller'),(child,'child')):
            assert actual and actual['uid']==os.getuid() and actual['state'] not in ('T','t','Z')
            assert actual['ticks']==recorded[name]['start_ticks'] and actual['argv']==recorded[name]['argv']
        assert parent['children']==[child['pid']] and child['ppid']==parent['pid']
        assert parent['SIGTERM_default_and_unblocked']
        assert any(a['pid']==child['pid'] and a['gpu']==device for a in busy)
        assert not any(a['pid']==parent['pid'] for a in busy)
        terminal=R/run/job/'followup_completion.json'
        assert not terminal.exists()
        entries=[x for x in prior['explicit_tier1_queue_plan'] if x['lane']==lane]
        assert [x['job'] for x in entries]==decision['successor_orders'][lane]
        assert all(not Path(x['destination']).exists() for x in entries)
        captures[lane]=dict(parent=parent,child=child,finish_path=str(terminal),next_jobs=entries,gpu_uuid=device)
    parked=[]
    for pid,expected in WAITERS.items():
        actual=process(pid)
        if actual is None:
            continue
        assert actual['uid']==os.getuid() and actual['state'] not in ('T','t','Z')
        assert not actual['children'] and not any(x['pid']==pid for x in busy)
        assert any(Path(a).name==expected for a in actual['argv'])
        parked.append(actual)
    return dict(at_server=now(),inputs=[approval,preflight,pin(__file__)],lanes=captures,parked_pending_supervisors=parked,
                active_gpu_processes=busy,signals_to_training_children=[])


def handle(identity):
    fd=os.open(f"/proc/{identity['pid']}",os.O_RDONLY|os.O_DIRECTORY)
    saved=os.fstat(fd)
    observed=os.stat(f"/proc/{identity['pid']}")
    assert (saved.st_dev,saved.st_ino)==(observed.st_dev,observed.st_ino)
    if not same(identity,process(identity['pid'])):
        os.close(fd)
        raise ProcessLookupError(identity['pid'])
    return fd


def signal_controller(fd,identity,action,expected_state=None):
    assert action in (signal.SIGSTOP,signal.SIGTERM,signal.SIGCONT)
    current=process(identity['pid'])
    assert same(identity,current) and current['uid']==os.getuid()
    if expected_state is not None:
        assert current['state']==expected_state
    if action in (signal.SIGSTOP,signal.SIGTERM):
        assert current['children']==identity['children']
    if action==signal.SIGTERM:
        assert current['SIGTERM_default_and_unblocked']
    saved=os.fstat(fd)
    observed=os.stat('stat',dir_fd=fd)
    live=os.stat(f"/proc/{identity['pid']}")
    assert (saved.st_dev,saved.st_ino)==(live.st_dev,live.st_ino) and observed.st_uid==current['uid']
    os.kill(identity['pid'],action)


def frozen_plan():
    return read(pin(WORK/'plan.json'))


def update(path,record):
    temp=path.with_name(f'.{path.name}.{os.getpid()}')
    with temp.open('x',encoding='utf-8') as f:
        json.dump(dict(at_server=now(),pid=os.getpid(),**record),f,indent=2)
        f.write('\n')
    os.replace(temp,path)


def seal_finish(path,job):
    terminal=pin(path)
    source=read(terminal)
    assert source['status'].startswith('training_complete') and source['job']==job
    pre=pin(path.parent/'followup_preflight.json')
    assert pre['sha256']==source['preflight_sha256']
    assert read(pre)['job']==job
    keep=[x for x in source['files'] if Path(x['path']).name in ('best_model.pt','best_selection_model.pt','run_manifest.json','selection_history.csv')]
    assert len(keep)==4
    for item in keep:
        p=Path(item['path'])
        assert p.parent==path.parent and p.stat().st_size==item['bytes']
        assert pin(p)['sha256']==item['sha256']
    return terminal


def harvest(lane, entry, home):
    old=entry['parent']; runner=entry['child']
    status_file=home/'state.json'
    parent_fd=handle(old)
    try:
        while True:
            parent=process(old['pid'])
            assert same(old,parent) and parent['state']=='T'
            child=process(runner['pid'])
            if child is None:
                raise RuntimeError('held parent failed to retain the native exit status')
            assert child['ticks']==runner['ticks'] and child['ppid']==old['pid']
            if child['state']=='Z':
                break
            assert same(runner,child)
            update(status_file,dict(status='waiting_for_natural_current_fit_exit',lane=lane,native_child_pid=runner['pid'],held_old_manager_pid=old['pid']))
            time.sleep(30)
        code=os.waitstatus_to_exitcode(child['wait_status'])
        if code:
            dump(home/'original_child_failed.json',dict(at_server=now(),exit_code=code,original_child=child,queue_advanced=False))
            return None
        completion=seal_finish(Path(entry['finish_path']),LANES[lane][0])
        timeboxed(lambda:child['pid'] not in {x['pid'] for x in gpu_rows()},seconds=60,interval=3)
        parent=process(old['pid'])
        assert same(old,parent) and parent['state']=='T' and parent['SIGTERM_default_and_unblocked'] and parent['children']==[child['pid']]
        assert same(old,parent)
        signal_controller(parent_fd,old,signal.SIGTERM,expected_state='T')
        signal_controller(parent_fd,old,signal.SIGCONT,expected_state='T')
        timeboxed(lambda: (p:=process(old['pid'])) is None or p['ticks']!=old['ticks'] or p['state']=='Z')
    finally:
        os.close(parent_fd)
    return dump(home/'native_terminal_handoff.json',dict(at_server=now(),status='original_child_exited_zero_before_old_controller_retired',
        inputs=[completion,pin(WORK/'plan.json'),pin(WORK/'armed.json')],terminal_wait_status=child['wait_status'],
        original_child_pid=runner['pid'],retired_controller_pid=old['pid'],old_controller_signal_sequence=['SIGTERM','SIGCONT'],
        training_child_signal_count=0))


def resource(lane):
    return ss.ready(ss.base_module()) if lane=='A6000' else pair.resource()


def check_job(entry):
    lane,job=entry['lane'],entry['job']
    checked(entry['config'])
    if lane=='A6000':
        cfg,_,gate=ss.base_module().verify(job)
        assert cfg['config_sha256']==entry['config']['sha256'] and gate==entry['original_resource_gate_sha256']
    else:
        result=pair.confirm_job(dict(entry,resource_probes=entry['original_resource_probes']))
        assert result['peak_reserved_bytes']==entry['peak_reserved_bytes']
    known=list(R.glob('training_*/*/'+job)) + list(R.glob('training_*/'+job))
    assert not known and not Path(entry['destination']).exists(), (job,known)


def child(lane,job):
    track=frozen_plan()
    settings=track['lanes'][lane]
    checked(pick_start(track))
    authorization=read(pin(WORK/'armed.json'))
    assert authorization['plan']==pin(WORK/'plan.json')
    state=json.loads((WORK/lane/'state.json').read_bytes())
    assert state['job']==job and state['pid']==os.getppid()
    assert state['status']=='starting_Tier1_native_child' or (
        state['status']=='running_Tier1_native_child' and state['child_pid']==os.getpid())
    entry,=[x for x in settings['next_jobs'] if x['job']==job]
    assert settings['gpu_uuid']==os.environ['CUDA_VISIBLE_DEVICES']
    check_job(entry)
    good,_=resource(lane)
    if not good:
        return 75
    base=Path(entry['destination']).parent
    assert base==R/f'training_compute_track_20261127_{lane}_attempt001'
    if lane=='A6000':
        ss.DEST=base
        ss.child(job)
    else:
        pair.trainer.RETRY_RUN=base
        pair.trainer.child(job)
    return 0


def pick_start(plan):
    return plan['inputs'][0]


def supervise(lane):
    timeboxed(lambda: (WORK/'armed.json').is_file(),seconds=120,interval=1)
    authority=frozen_plan()
    armed=read(pin(WORK/'armed.json'))
    assert armed['plan']==pin(WORK/'plan.json')
    home=WORK/lane
    assert armed['replacement_supervisors'][lane]['pid']==os.getpid()
    entry=authority['lanes'][lane]
    finished=harvest(lane,entry,home)
    if not finished:
        update(home/'state.json',dict(status='native_failure_requires_review',lane=lane))
        return 1
    path=R/f'training_compute_track_20261127_{lane}_attempt001'
    path.mkdir(mode=0o700)
    locks={'L40':'.A4_contact_pair_recovery_L40.lock','A6000':'.ComputeTrack_A6000_training.lock'}
    with (O/locks[lane]).open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        done=[]
        for item in entry['next_jobs']:
            job=item['job']
            check_job(item)
            started=now()
            for attempt in range(1,16):
                while True:
                    current()
                    good,obs=resource(lane)
                    if good:
                        break
                    update(home/'state.json',dict(status='waiting_for_original_resource_gate',lane=lane,job=job,resources=obs))
                    time.sleep(30)
                cmd=[PYTHON,'-B','-u',str(Path(__file__).resolve()),'--child','--lane',lane,'--job',job]
                env=dict(os.environ,CUDA_VISIBLE_DEVICES=entry['gpu_uuid'],OMP_NUM_THREADS='8',MKL_NUM_THREADS='1',
                         OPENBLAS_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1',
                         TORCH_HOME=str(R.parent.parent.parent/'literature_baselines/cache/torch'))
                if lane=='A6000':
                    env.update(MKL_NUM_THREADS='8',OPENBLAS_NUM_THREADS='8',XDG_CACHE_HOME=str(R/'cache'),TMPDIR=str(R/'tmp'))
                update(home/'state.json',dict(status='starting_Tier1_native_child',lane=lane,job=job,attempt=attempt,resources=obs))
                log=home/f'{job}_attempt{attempt:03d}.log'
                with log.open('xb') as f:
                    running=subprocess.Popen(cmd,cwd=R,env=env,stdout=f,stderr=subprocess.STDOUT)
                    while running.poll() is None:
                        update(home/'state.json',dict(status='running_Tier1_native_child',lane=lane,job=job,child_pid=running.pid,attempt=attempt))
                        time.sleep(20)
                rc=running.returncode
                if rc==75 and not Path(item['destination']).exists():
                    continue
                if rc:
                    dump(home/f'{job}_failure.json',dict(at_server=now(),job=job,exit_code=rc,log=pin(log)))
                    return rc
                finished_fit=seal_finish(Path(item['destination'])/'followup_completion.json',job)
                done.append(dump(home/f'{job}_terminal_success.json',dict(at_server=now(),job=job,start=started,exit_code=0,
                    inputs=[finished_fit,pin(WORK/'plan.json'),pin(log)],scientific_acceptance='pending')))
                break
            else:
                raise TimeoutError(job)
        dump(home/'receipt.json',dict(at_server=now(),status='tier1_lane_completed_pending_independent_acceptance',
            lane=lane,inputs=[finished,pin(WORK/'plan.json'),*done],fit_count=len(done)+1,
            post_submission_jobs_launched=0,P2_dispatched=False))
        update(home/'state.json',dict(status='tier1_lane_complete_available_for_P2_or_clean_reassessment',lane=lane))
    return 0


def arm():
    data=latch_inputs()
    assert not WORK.exists()
    WORK.mkdir(mode=0o700)
    plan=dump(WORK/'plan.json',data)
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
    jobs={}
    for lane in LANES:
        home=WORK/lane
        home.mkdir(mode=0o700)
        argv=[PYTHON,'-B','-u',str(Path(__file__).resolve()),'--run','--lane',lane]
        with (home/'manager.log').open('xb') as f:
            jobs[lane]=(subprocess.Popen(argv,cwd=R,env=env,stdout=f,stderr=subprocess.STDOUT,start_new_session=True),argv)
    held=[]
    try:
        for identity in [*data['parked_pending_supervisors'],*(x['parent'] for x in data['lanes'].values())]:
            fd=handle(identity)
            assert (state:=process(identity['pid']))['children']==identity['children'] and state['state'] not in ('T','t','Z')
            signal_controller(fd,identity,signal.SIGSTOP)
            held.append((fd,identity))
            timeboxed(lambda:(p:=process(identity['pid'])) and p['ticks']==identity['ticks'] and p['state']=='T')
            assert process(identity['pid'])['children']==identity['children']
        live_gpu=gpu_rows()
        for lane,record in data['lanes'].items():
            proc=process(record['child']['pid'])
            assert same(record['child'],proc) and proc['state'] not in ('T','t','Z')
            assert any(x['pid']==proc['pid'] and x['gpu']==LANES[lane][2] for x in live_gpu)
        assert all(p.poll() is None for p,_ in jobs.values())
        armed=WORK/'armed.json'
        update(armed,dict(status='legacy_dispatch_held_while_both_original_GPU_children_continue',
            plan=plan,held_processes=[process(x['pid']) for _,x in held],original_gpu_children=live_gpu,
            replacement_supervisors={k:dict(pid=x[0].pid,argv=x[1]) for k,x in jobs.items()},signals_to_training_children=[],
            new_GPU_fits_started=0,recovery='Held old processes remain available for SIGCONT before native handoff; replacement managers must be stopped first.'))
        print(pin(armed))
    except BaseException:
        for fd,identity in reversed(held):
            live=process(identity['pid'])
            if same(identity,live) and live['state']=='T':
                signal_controller(fd,identity,signal.SIGCONT,expected_state='T')
        raise
    finally:
        for fd,_ in held:
            os.close(fd)


def main():
    cli=ArgumentParser(description=__doc__)
    g=cli.add_mutually_exclusive_group(required=True)
    for mode in ('check','arm','run','child'):
        g.add_argument('--'+mode,action='store_true')
    cli.add_argument('--lane',choices=LANES)
    cli.add_argument('--job')
    args=cli.parse_args()
    if args.child:
        return child(args.lane,args.job)
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    if args.run:
        return supervise(args.lane)
    assert args.lane is None and args.job is None
    if args.check:
        plan=latch_inputs()
        print(json.dumps(dict(lanes={k:dict(parent=v['parent']['pid'],child=v['child']['pid'],successors=[x['job'] for x in v['next_jobs']])
                                    for k,v in plan['lanes'].items()},parked_waiters=[x['pid'] for x in plan['parked_pending_supervisors']],
                              controller_identity_guard='procfs_fd_inode_uid_argv_and_start_ticks',write_or_signal=False)))
        return 0
    arm()
    return 0


if __name__=='__main__':
    raise SystemExit(main())
