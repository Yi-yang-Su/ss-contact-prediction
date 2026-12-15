"""Prepare a separate runtime config without modifying the distribution."""
import argparse,csv,hashlib,json,re,os
from pathlib import Path

def table(path):
    with path.open(newline='',encoding='utf8') as f:
        return list(csv.DictReader(f,delimiter='\t'))

def checked(path,expected):
    if not path.is_file():
        raise FileNotFoundError(f"Required file missing: {path}. Expected SHA-256 {expected}")
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(2**20),b''):
            h.update(b)
    if h.hexdigest()!=expected:
        raise ValueError(f"Wrong hash for {path}. Expected SHA-256 {expected}")
    return path.resolve()

def resolve(repo,run,data,output,teacher_root=None,bindings=None,project=None,need_data=True):
    index=repo/'manifests'
    keys={x['run']:x for x in table(index/'checkpoints.tsv')}
    if run not in keys:
        raise KeyError('Unknown run. See manifests/checkpoints.tsv')
    item=keys[run]
    config=json.loads(checked(repo/item['config_path'],item['config_sha256']).read_text())
    roots={'<DATA_ROOT>':data,'<OUTPUT_ROOT>':output,'<PROJECT_ROOT>':project}
    tid=item['teacher_id']
    teacher=None
    if tid:
        refs={x['teacher_id']:x for x in table(index/'teacher_dependencies.tsv')}
        entry=refs[tid]
        if entry['seed']!=item['seed']:
            raise ValueError('Teacher seed mismatch')
        if bindings and tid in bindings:
            src=Path(bindings[tid])
        elif teacher_root:
            src=teacher_root/tid/'best_ss_model.pt'
        else:
            raise FileNotFoundError('Provide --bindings or --teachers for '+tid+' (see manifests/teacher_dependencies.tsv)')
        try:
            teacher=checked(src,entry['source_sha256'])
        except ValueError:
            if not entry.get('portable_sha256'):
                raise
            teacher=checked(src,entry['portable_sha256'])
    def substitute(v):
        if isinstance(v,list):return [substitute(x) for x in v]
        if isinstance(v,dict):return {k:substitute(x) for k,x in v.items()}
        if not isinstance(v,str):return v
        if v.startswith('<TEACHER_ROOT>'):
            if not teacher or v!='<TEACHER_ROOT>/'+tid+'/best_ss_model.pt':
                raise ValueError('Unregistered teacher dependency')
            return str(teacher)
        for token,root in roots.items():
            if v.startswith(token+'/'):
                if root is None:raise ValueError('Missing runtime root '+token)
                path=(root/v[len(token)+1:]).resolve()
                if not path.is_relative_to(root.resolve()):raise ValueError('Invalid relative path')
                return str(path)
        if re.search(r'<[A-Z_]+ROOT>',v):raise ValueError('Unresolved location')
        return v
    result=substitute(config)
    if need_data and not Path(result['data']['data_dir']).is_dir():
        raise FileNotFoundError('Training input unavailable: '+result['data']['data_dir']+'. See manifests/DATA_SOURCES.md')
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('run')
    for arg in ('data','output','teachers','bindings','project','write','weights'):
        p.add_argument('--'+arg,type=Path,required=arg in ('data','output','write','weights'))
    p.add_argument('--inference-only',action='store_true',help='Do not require the training dataset')
    a=p.parse_args()
    repo=Path(__file__).resolve().parents[2]
    settings=resolve(repo,a.run,a.data,a.output,a.teachers,json.loads(a.bindings.read_text()) if a.bindings else {},a.project,not a.inference_only)
    item=next(x for x in table(repo/'manifests/checkpoints.tsv') if x['run']==a.run)
    checked(a.weights/item['filename'],item['sha256'])
    with a.write.open('x',encoding='utf8') as fp:
        json.dump(settings,fp,indent=2)
    print('Verified checkpoint and wrote private runtime configuration.')
