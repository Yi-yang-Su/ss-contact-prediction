"""Bind C2 and C3 evaluation denominators to the frozen target and homology ledgers."""
from argparse import ArgumentParser
from collections import Counter
from csv import DictReader, DictWriter
from datetime import datetime
from pathlib import Path
from replay_current_goal_with_A3_archived_common_support_remote import O, R, checked, dump, pin, read

S = R.parents[2] / 'docs/manuscripts/submission'
FREEZE = O / 'data_freeze_attempt002'
MAIN = ('pdb_timesplit_2025_02_nr25', 'cameo_timesplit_2025_02_nr25')
PUBLIC = ('casp13_full', 'casp14_full', 'casp15', 'casp16', 'cb513', 'ts115', 'pdb_timesplit_nr25')
QUARTERS = tuple(kind + '_future_' + period + '_nr25' for kind in ('pdb', 'cameo')
                 for period in ('2025q2', '2025q3', '2025q4', '2026q1', '2026q2', '2026q3'))
FILTERS = ('CATH', 'AFDB', 'union')


def table(ref):
    with checked(ref).open(newline='') as stream:
        return list(DictReader(stream, delimiter='\t'))


def pick(source, name):
    value, = [x for x in source if Path(x['path']).name == name]
    return value


def indexed(items):
    out = {(x['cohort'], x['target_id']): x for x in items}
    assert len(out) == len(items)
    return out


def write(path, items):
    with path.open('x', newline='') as f:
        writer = DictWriter(f, fieldnames=list(items[0]), delimiter='\t', lineterminator='\n')
        writer.writeheader()
        writer.writerows(items)
    return pin(path)


def run(output):
    active = read(pin(O / 'UNIFIED_CURRENT_PHASE.json'))['server_only_current']
    auth = active['current_authorized_compute_track_20261127']
    plan = read(auth)['plan']
    checked(plan)
    old_ref = active['A1_server_membership_and_seed_score_replay']
    old = pick(read(old_ref)['inputs'], '001_cohort_disposition.tsv')
    matched_ref = active['A1_matched_full_and_actual_fit_search_evidence']
    matched = pick(read(matched_ref)['outputs'], 'matched_full_sources_cohort_disposition.tsv')
    cohort_ref = pin(FREEZE / 'cohorts.tsv')
    hdf5_ref = pin(FREEZE / 'inputs.tsv')
    archive_filter = pin(S / 'supplementary/data/reviewer_evidence/A1_filter_directions.tsv')
    archive_flow = pin(S / 'supplementary/data/quarterly_cohort_flow.tsv')
    targets = table(cohort_ref)
    by_cohort = {c: sorted((x for x in targets if x['cohort'] == c), key=lambda x: int(x['source_row']))
                 for c in (*MAIN, *PUBLIC, *QUARTERS)}
    assert len(targets) == 10411 and set(x['cohort'] for x in targets) == set(by_cohort)
    official = indexed(table(old))
    extended = indexed(table(matched))
    assert indexed(targets).keys() == official.keys() == extended.keys()
    hdf5 = {}
    for entry in table(hdf5_ref):
        if entry['cohort'] in by_cohort:
            path = Path(entry['frozen_path'])
            assert path.is_file() and path.stat().st_size == int(entry['bytes'])
            assert path.parent.name == entry['cohort']
            hdf5.setdefault(entry['cohort'], []).append(dict(path=str(path), sha256=entry['sha256'], bytes=int(entry['bytes'])))
    assert set(hdf5) == set(by_cohort)
    for files in hdf5.values():
        assert {'sequences.h5', 'metadata.h5', 'structures.h5', 'constraints.h5', 'stats.json'} <= {Path(f['path']).name for f in files}
    frozen_ids = {x['target_id'].strip().upper() for c in MAIN for x in by_cohort[c]}
    frozen_sequences = {x['sequence_sha256'] for c in MAIN for x in by_cohort[c]}
    memberships = []
    counts = []

    def overall_count(cohort, mode, subset, selected):
        counts.append(dict(cohort=cohort, length_policy=mode, subset=subset, targets=len(selected),
                           valid_ss8_residues=sum(int(x['valid_ss8_residues']) for x in selected),
                           coordinate_residues=sum(int(x['mapped_coordinate_residues']) for x in selected)))

    for cohort, cohort_rows in by_cohort.items():
        assert [int(x['source_row']) for x in cohort_rows] == list(range(len(cohort_rows)))
        chosen = {}
        for x in cohort_rows:
            chosen.setdefault(x['sequence_sha256'], x['target_id'])
        decisions = []
        for x in cohort_rows:
            key = x['cohort'], x['target_id']
            hist, new = official[key], extended[key]
            assert hist['sequence_sha256'] == new['query_sha256'] == x['sequence_sha256']
            assert int(hist['sequence_length']) == int(x['sequence_length'])
            retained = {}
            for k, label in (('CATH', 'CATH'), ('AFDB', 'AFDB_historical'), ('union', 'union')):
                assert hist[label] in ('exclude_hit', 'retain_no_reported_hit')
                retained[k] = hist[label] == 'retain_no_reported_hit'
                assert int(not retained[k]) == int(new['old_' + k + '_reported_hit'])
            assert retained['union'] == (retained['CATH'] and retained['AFDB'])
            ss_eligible = x['route_d01_length_eligible'] == 'True'
            pair_eligible = x['route_pair_length_eligible'] == 'True'
            overlap_id = x['target_id'].strip().upper() in frozen_ids
            overlap_seq = x['sequence_sha256'] in frozen_sequences
            length = int(x['sequence_length'])
            assert not pair_eligible or ss_eligible
            decisions.append(dict(
                cohort=cohort, cohort_family='frozen_main' if cohort in MAIN else ('public' if cohort in PUBLIC else 'quarterly'),
                source_row=int(x['source_row']), target_id=x['target_id'], sequence_sha256=x['sequence_sha256'],
                length=length, loader_padded_length=int(x['loader_padded_length']),
                valid_ss8_residues=int(x['valid_ss8_residues']), mapped_coordinate_residues=int(x['mapped_coordinate_residues']),
                SS_only_eligible=int(ss_eligible), pair_eligible=int(pair_eligible), supplemental_long=int(ss_eligible and not pair_eligible),
                exact_dedup_representative=int(chosen[x['sequence_sha256']] == x['target_id']),
                exact_dedup_target_id=chosen[x['sequence_sha256']],
                A1_25pct_CATH=int(retained['CATH']), A1_25pct_AFDB=int(retained['AFDB']), A1_25pct_union=int(retained['union']),
                matched_CATH_no_reported_hit=1-int(new['matched_CATH_reported_hit']),
                matched_AFDB_no_reported_hit=1-int(new['matched_AFDB_reported_hit']),
                matched_union_no_reported_hit=1-int(new['matched_union_reported_hit']),
                frozen_id_match=int(overlap_id), frozen_sequence_match=int(overlap_seq),
                strict_non_overlapping=int(not overlap_id and not overlap_seq),
            ))
        memberships.extend(decisions)
        overall_count(cohort, 'raw_HDF5', 'catalog', decisions)
        for mode in ('SS_only_eligible', 'pair_eligible'):
            base = [x for x in decisions if x[mode]]
            overall_count(cohort, mode, 'original', base)
            for subset, key in (('exact_dedup', 'exact_dedup_representative'),
                                *((f'A1_25pct_{x}', f'A1_25pct_{x}') for x in FILTERS)):
                overall_count(cohort, mode, subset, [x for x in base if x[key]])
            if cohort in QUARTERS:
                overall_count(cohort, mode, 'strict_non_overlapping', [x for x in base if x['strict_non_overlapping']])
        if cohort in MAIN:
            overall_count(cohort, 'SS_only_eligible', 'additional_769_1024', [x for x in decisions if x['supplemental_long']])
    indexed_counts = {(r['cohort'], r['length_policy'], r['subset']): r['targets'] for r in counts}
    for cohort, all_ss, matched_ss, long in zip(MAIN, (376, 3050), (369, 2869), (7, 181)):
        assert indexed_counts[cohort, 'SS_only_eligible', 'original'] == all_ss
        assert indexed_counts[cohort, 'pair_eligible', 'original'] == matched_ss
        assert indexed_counts[cohort, 'SS_only_eligible', 'additional_769_1024'] == long
    archive = table(archive_filter)
    assert len(archive) == 483 and set(x['dataset'] for x in archive) == set(by_cohort)
    for c, original, union in (('ts115', 82, 53), ('cb513', 393, 123)):
        assert indexed_counts[c, 'SS_only_eligible', 'original'] == original
        assert indexed_counts[c, 'SS_only_eligible', 'A1_25pct_union'] == union
    flow = {x['dataset']: x for x in table(archive_flow)}
    mismatches = {}
    for cohort in QUARTERS:
        seq_absent = sum(x['sequence_sha256'] not in frozen_sequences for x in by_cohort[cohort])
        declared = int(flow[cohort]['sequences_absent_from_both_references'])
        assert int(flow[cohort]['exported_targets']) == len(by_cohort[cohort])
        if seq_absent != declared:
            mismatches[cohort] = dict(current=seq_absent, historical=declared)
    output.mkdir(mode=0o700)
    m = write(output / 'C2_C3_exact_target_memberships.tsv', memberships)
    d = write(output / 'C2_C3_cohort_denominator_ledger.tsv', counts)
    return dump(output / 'receipt.json', dict(
        at_server=datetime.now().astimezone().isoformat(),
        status='C2_C3_frozen_reference_public_and_quarter_membership_ledgers_verified',
        inputs=[pin(__file__), auth, plan, old_ref, old, matched_ref, matched, cohort_ref, hdf5_ref, archive_filter, archive_flow],
        outputs=[m, d], dataset_count=len(by_cohort), target_count=len(memberships), counts_by_family=Counter(x['cohort_family'] for x in memberships),
        main_common_PDB_CAMEO=[369, 2869], main_all_SS_only_PDB_CAMEO=[376, 3050], main_extra_long_PDB_CAMEO=[7, 181],
        exact_dedup='same byte-frozen sequence hash within cohort, first frozen source row represents sequence',
        A1_policy='keep archived CATH/AFDB/union filter, carry verified matched search sensitivity separately',
        quarterly='exact target identifier or exact sequence overlap with either frozen main cohort excluded',
        quarterly_historical_sequence_only_recount_differences=mismatches,
        frozen_hdf5=hdf5, hdf5_integrity_scope='frozen inventory digest, paths and sizes read back, expected content hashes required at GPU input adoption',
        absolute_prediction_scores_computed=False, scientific_acceptance='pending_clean_gpu_reevaluation',
    ))


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    print(run(parser.parse_args().output))
