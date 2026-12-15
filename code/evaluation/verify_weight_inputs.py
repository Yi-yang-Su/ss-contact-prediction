"""Verify distribution files without loading tensors or executing a model."""
import argparse
from pathlib import Path
from resolve_checkpoint import checked, table

def require(flag,msg):
    if not flag:
        raise ValueError(msg)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('data','weights','teachers'):
        p.add_argument('--'+key,type=Path)
    a=p.parse_args()
    if not any((a.data,a.weights,a.teachers)):
        p.error('Choose at least one of --data, --weights or --teachers.')
    root=Path(__file__).resolve().parents[2]
    m=root/'manifests'
    if a.data:
        rows=table(m/'data_files.tsv')
        require(len(set((r['cohort'],r['file']) for r in rows))==len(rows)==105,'HDF5 manifest')
        for r in rows:
            f=checked(a.data/r['cohort']/r['file'],r['sha256'])
            require(f.stat().st_size==int(r['bytes']),r['file'])
        print('105 HDF5 files verified')
    refs=table(m/'teacher_dependencies.tsv')
    if a.teachers:
        for r in refs:
            f=a.teachers/r['teacher_id']/'best_ss_model.pt'
            try:
                checked(f,r['portable_sha256'])
            except ValueError:
                checked(f,r['source_sha256'])
        print(len(refs),'teacher dependencies verified')
    if a.weights:
        rows=table(m/'checkpoints.tsv')
        for field in ('source_sha256','sha256','run','filename','config_path'):
            require(len({r[field] for r in rows})==len(rows)==64,'checkpoint key '+field)
        require(sum(int(r['s6_included']) for r in rows)==46,'S6 count')
        for r in rows:
            f=checked(a.weights/r['filename'],r['sha256'])
            require(f.stat().st_size==int(r['bytes']),r['filename'])
            checked(root/r['config_path'],r['config_sha256'])
            if r['teacher_id']:
                require(any(v['teacher_id']==r['teacher_id'] and v['seed']==r['seed'] for v in refs),r['run'])
        print('64 checkpoint files and configuration links verified')
if __name__=='__main__':
    main()
