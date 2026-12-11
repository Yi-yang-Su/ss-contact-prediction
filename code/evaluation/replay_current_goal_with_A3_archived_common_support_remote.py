"""Replay fixed A3 predictions and attach the outputs to the frozen manuscript evidence ledger."""
import argparse
import csv
import hashlib
import io
import json
import os
from datetime import datetime
from pathlib import Path
import subprocess
import sys
from time import monotonic
from zipfile import ZipFile

R = Path(__file__).resolve().parent.parent
O = R / 'outputs'
STEPS = ('compute_fixed_comparisons', 'independent_rescore_and_bootstrap')

def pin(path):
    path = Path(path)
    with path.open('rb') as handle:
        return {'path': str(path), 'sha256': hashlib.file_digest(handle, 'sha256').hexdigest()}

def checked(binding):
    path = Path(binding['path'])
    assert pin(path) == binding, path
    return path

def read(binding):
    return json.loads(checked(binding).read_text())

def dump(path, value):
    with path.open('x', encoding='utf-8') as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write('\n')
    return pin(path)

def now():
    return datetime.now().astimezone().isoformat(timespec='seconds')

def parse_tsv(data):
    with io.StringIO(data.decode(), newline='') as handle:
        return list(csv.DictReader(handle, delimiter='\t'))

def write_tsv(path, rows):
    with path.open('x', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter='\t', lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    return pin(path)

def run_steps(out, frozen):
    scripts = [checked(frozen['A3_generator']), checked(frozen['A3_score_verifier'])]
    for name, script in zip(STEPS, scripts, strict=True):
        log = out / (name + '.log')
        command = [sys.executable, '-B', str(script), frozen['manifest']['path'], str(out / 'a3')]
        env = dict(os.environ, CUDA_VISIBLE_DEVICES='', PYTHONDONTWRITEBYTECODE='1', TMPDIR=str(out),
                   OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1')
        started = now()
        clock = monotonic()
        with log.open('xb') as handle:
            result = subprocess.run(command, cwd=out, env=env, stdout=handle, stderr=subprocess.STDOUT, timeout=480)
        record = dump(out / (name + '.json'), dict(
            started_at=started, finished_at=now(), seconds=round(monotonic()-clock, 3),
            command=command, script=pin(script), exit_code=result.returncode, log=pin(log),
        ))
        if result.returncode:
            raise RuntimeError(f'{name} exited with {result.returncode}; see {log}')
        yield record

def verify_prior(frozen):
    prior = read(frozen['prior_manifest'])
    outputs = prior['outputs']
    assert len(outputs) == 155
    for name, binding in outputs.items():
        assert checked(binding).name == name
    checked_tables = prior['full_formula_or_manifest_checked_table_artifacts']
    assert len(checked_tables) == 14
    for binding in checked_tables.values():
        checked(binding)
    return prior

def verify_a3_products(folder, frozen):
    producer = pin(folder/'receipt.json')
    verifier = pin(folder/'independent_readback.json')
    production, independent = read(producer), read(verifier)
    archived = read(frozen['A3_archived_producer'])
    original_check = read(frozen['A3_archived_independent'])
    actual = {checked(binding).name: binding for binding in production['outputs']}
    expected = {checked(binding).name: binding for binding in archived['outputs']}
    assert len(actual) == len(expected) == 4
    assert {n:r['sha256'] for n,r in actual.items()} == {n:r['sha256'] for n,r in expected.items()}
    relevant = ('counts','original_replay_points','stored_partitions_recreated',
                'bootstrap_replicate_differences_recomputed','group_choice_interval_direction_changes',
                'added_formal_P1_pairs','scientific_acceptance','submission_ready')
    assert all(independent[k]==original_check[k] for k in relevant)
    assert independent['original_replay_points'] == 448 and independent['bootstrap_replicate_differences_recomputed'] == 4480000
    assert independent['maximum_absolute_quantile_disagreement'] <= 5e-14
    assert producer in independent['inputs']
    return actual, producer, verifier

def verify_document_data(out, frozen, actual):
    source = actual['A3_direct_external_method_grouped_comparisons.tsv']
    rows = parse_tsv(checked(source).read_bytes())
    pieces = {
        'D754': [r for r in rows if (r['left_method'],r['right_method'])==('porter6','spot_1d_single')],
        'D755': [r for r in rows if r['metric']=='protein_mean'],
    }
    assert [len(pieces[k]) for k in ('D754','D755')]==[112,336]
    table_rows = dict(frozen['manuscript_A3_rows'])
    assert set(table_rows)=={'D754','D755','D756'}
    refs = {k:write_tsv(out/Path(table_rows[k]['archive_member']).name, subset) for k,subset in pieces.items()}
    refs['D756'] = actual['A3_external_method_pair_target_bindings.tsv.gz']
    with ZipFile(checked(frozen['core'])) as package:
        data_index = {row['project_file']:row for row in parse_tsv(package.read('DATA_INDEX.tsv'))}
        for k, binding in refs.items():
            expected = table_rows[k]
            member = expected['archive_member']
            assert len(package.read(member))==int(expected['source_bytes'])
            assert hashlib.sha256(package.read(member)).hexdigest()==binding['sha256']==expected['source_sha256']
            assert data_index[member]['source_key']==k and data_index[member]['sha256']==binding['sha256']
    return refs

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    manifest = args.manifest.resolve(strict=True)
    out = args.output.resolve()
    assert manifest.is_relative_to(O) and out.is_relative_to(O) and out!=O
    manifest_ref = pin(manifest)
    frozen = read(manifest_ref)
    assert frozen['entry']==pin(__file__)
    policy = read(frozen['policy'])
    assert policy['authorized_write_root']==str(R)
    assert policy['all_task_output_writes_server_only'] and not policy['result_downloads_allowed']
    assert not policy['local_experiment_writes_allowed']

    for binding in frozen['manuscript_bindings']:
        checked(binding)
    prior = verify_prior(frozen)
    out.mkdir(mode=0o700)
    steps = list(run_steps(out, dict(frozen, manifest=manifest_ref)))
    actual, produced, verified = verify_a3_products(out/'a3', frozen)
    refs = verify_document_data(out, frozen, actual)
    new = {**actual, **{checked(r).name:r for r in refs.values() if r not in actual.values()}}
    assert len(new)==6 and not (new.keys() & prior['outputs'].keys())
    outputs = {**prior['outputs'], **new}
    table_checks = dict(prior['full_formula_or_manifest_checked_table_artifacts'], **refs)
    assert len(outputs)==161 and len(table_checks)==17
    all_sources = {r['source_key']:r for r in parse_tsv(checked(frozen['source_register']).read_bytes())}
    assert len(all_sources)==464
    for key,row in frozen['manuscript_A3_rows'].items():
        assert all_sources[key]==row
    source_keys = set(prior['source_keys']) | set(refs)
    assert source_keys <= all_sources.keys() and len(source_keys)==258
    citations_covered = sum(int(all_sources[key]['citation_count']) for key in source_keys)
    all_citations = sum(int(row['citation_count']) for row in all_sources.values())
    assert (citations_covered, all_citations)==(276,501)
    digest = dump(out/'deterministic_output_hashes.json',dict(
        at_server=now(), outputs=outputs, prior_completed_outputs=prior['outputs'],
        new_outputs=new, full_formula_or_manifest_checked_table_artifacts=table_checks,
        source_keys=sorted(source_keys), fresh_a3_source_keys={k:refs[k] for k in sorted(refs)},
        verified_current_core_members=sorted(set(prior['verified_current_core_members'])|
            {row['archive_member'] for row in frozen['manuscript_A3_rows'].values()}),
        archive_member_to_replay_basename=prior['archive_member_to_replay_basename'],
        replayed_with_numeric_tolerance=prior['replayed_with_numeric_tolerance'],
        run_receipts=[*steps,produced,verified],
        manuscript_source_keys=len(all_sources), citation_occurrences=all_citations,
        manuscript_source_keys_replayed_or_checked=len(source_keys),
        citation_occurrences_replayed_or_checked=citations_covered,
    ))
    receipt = dump(out/'receipt.json',dict(at_server=now(),
        status='A3_archived_common_support_freshly_replayed_and_current_manuscript_data_checked',
        inputs=[pin(__file__), manifest_ref, frozen['prior_manifest'], frozen['source_register'], frozen['core'],
                *steps, produced, verified], outputs=[digest, *new.values()],
        outputs_in_entry=len(outputs), reused_and_rehashed=len(prior['outputs']), freshly_replayed_and_byte_matched=len(new),
        fresh_comparison_rows=448, independently_recomputed_bootstrap_differences=4480000,
        source_table_checks=len(table_checks), rebound_source_keys=sorted(refs),
        manuscript_source_keys_covered=len(source_keys), manuscript_source_keys_total=len(all_sources),
        citations_covered=citations_covered, citations_total=all_citations,
        original_inference_run_recreated=False, new_predictions=False, GPU_positive_controls='pending',
        scientific_acceptance='pending', author_confirmation='pending', submission_ready=False))
    print(json.dumps(receipt))

if __name__ == '__main__':
    main()
