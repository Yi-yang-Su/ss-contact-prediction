"""Regenerate the frozen submission figures, without GPU access."""
from pathlib import Path
import argparse, os, sys, subprocess, hashlib, json
ROOT=Path(__file__).resolve().parents[2]
HERE=Path(__file__).resolve().parent

def render(out):
    out=out.resolve()
    if out.is_relative_to(ROOT):
        raise ValueError('Use a fresh directory outside this checkout')
    out.mkdir(parents=True, exist_ok=False)
    figures=out/'as_printed'
    figures.mkdir()
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='',MPLCONFIGDIR=str(out/'cache'),PYTHONDONTWRITEBYTECODE='1',
             OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',SI_FIG_OUT=str(figures))
    def run(script,*args):
        subprocess.run([sys.executable,'-B',HERE/(script+'.py'),*args],env=env,cwd=ROOT,check=True)
    workbook=out/'Additional_file_2_Supplementary_Tables.xlsx'
    run('build_supplementary_tables','--output',workbook)
    run('verify_supplementary_tables',workbook)
    run('derive_cases',out/'C4_cameo_contact_case_selection.tsv')
    run('draw_main_figures','--check')
    run('draw_main_figures','--output',figures)
    run('draw_architecture','--outdir',figures)
    run('study_workflow')
    run('draw_external_comparisons')
    run('draw_submission_comparisons','--output',figures)
    run('draw_figs13_9nh1a_case_20261206','--outdir',figures)
    run('draw_figs14_contact_head_schedule_3seed','--outdir',figures)
    results={}
    for p in sorted(out.rglob('*')):
        if p.is_file() and 'cache' not in p.relative_to(out).parts:
            results[p.relative_to(out).as_posix()]=hashlib.sha256(p.read_bytes()).hexdigest()
    (out/'outputs.json').write_text(json.dumps(results,indent=2)+'\n')
    print('Completed the revised display replay including S6 and S9. No release approval.')
if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Run without -O')
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output',required=True,type=Path)
    render(ap.parse_args().output)
