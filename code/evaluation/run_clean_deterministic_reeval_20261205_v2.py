"""Produce deterministic raw predictions for the December 5 clean reevaluation."""
from argparse import ArgumentParser
from collections import Counter
from csv import DictReader, DictWriter
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import sys

from compute_track_20261127_bind_C2_C3_frozen_cohort_membership_remote_v2 import MAIN, PUBLIC, QUARTERS
from compute_track_20261127_tier1_dispatch_remote_v2 import LANES, WORK as TIER1, gpu_rows
from replay_current_goal_with_A3_archived_common_support_remote import O, R, checked, dump, pin, read

OUT = O / 'clean_reeval_20261205'
PREP = R / 'prepared/compute_track_20261127_p2_reldist_attempt001'
P1 = R / 'inputs/internal_paper_inference_attempt002/receipt.json'
MODELS = 'current_C1_C2_available_checkpoint_native_and_C2_scope_verified'
COHORTS = 'current_C2_C3_frozen_21_cohort_membership_and_denominator_verified'
INPUT_OUTPUT_NAMES = ('C2_37_checkpoint_model_order_and_availability.tsv', 'C2_C3_exact_target_memberships.tsv')
FIELDS = ('model', 'cohort', 'batch_size', 'purpose', 'length_policy', 'targets')


def read_table(ref):
    with checked(ref).open(newline='') as stream:
        return list(DictReader(stream, delimiter='\t'))


def file_ref(record, key):
    return {'path': record[key + '_path'], 'sha256': record[key + '_sha256']}


def inputs():
    current = read(pin(O / 'UNIFIED_CURRENT_PHASE.json'))['server_only_current']
    leading = current['current_authorized_compute_track_20261127']
    order = read(leading)['plan']
    checked(order)
    assert order['sha256'] == 'c14072b77f08103ca35761cc5fcc156ed2948a9bb1e352dd06787682755bec5e'
    provenance = [current[MODELS], current[COHORTS], current['current_C1B_P2_isolated_matched_design_manifest']]
    files = [read(item) for item in provenance]
    data = []
    for doc, name in zip(files, INPUT_OUTPUT_NAMES):
        target, = [entry for entry in doc['outputs'] if Path(entry['path']).name == name]
        data.append(target)
    assert len(files[0]['outputs']) == 2 and files[0]['candidates'] == 37
    return [leading, order, *provenance, *data], files, read_table(data[0]), read_table(data[1])


def matrix(models, memberships):
    partition_count = Counter()
    for row in memberships:
        for policy in ('pair_eligible', 'SS_only_eligible'):
            partition_count[row['cohort'], policy] += int(row[policy])
    schedule = []
    for model in models:
        name = model['model']
        contact = model['contact_head'] == 'True'
        family = model['family']

        def add(cohort, batch, purpose, policy):
            schedule.append(dict(model=name, cohort=cohort, batch_size=batch, purpose=purpose,
                                 length_policy=policy, targets=partition_count[cohort, policy]))

        core = 'pair_eligible' if contact else 'SS_only_eligible'
        for cohort in MAIN:
            add(cohort, 1, 'frozen_common_and_SS_long_layers', core)
        if family != 'A4_tier1' or name.startswith('ss_no_crf_'):
            for cohort in PUBLIC:
                add(cohort, 1, 'public_original_dedup_A1_filters', core)
        if family == 'historical_P1':
            for cohort in QUARTERS:
                add(cohort, 1, 'quarter_all_and_strict_non_overlapping', core)
        if name.startswith('next_p1_e11_joint_'):
            add(MAIN[0], 2, 'E11_padded_batch_sensitivity', 'pair_eligible')
    assert len(schedule) == 290 and len({(x['model'], x['cohort'], x['batch_size']) for x in schedule}) == 290
    assert sum(x['purpose'] == 'E11_padded_batch_sensitivity' for x in schedule) == 3
    return schedule


def print_plan():
    references, _, models, members = inputs()
    cases = matrix(models, members)
    return dict(inputs=references, prediction_cells=len(cases), by_purpose=Counter(x['purpose'] for x in cases),
                by_availability=Counter(x['status'] for x in models), cohorts=len({x['cohort'] for x in cases}))


def idle_gpu(uuid):
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == uuid
    lane, = [k for k, v in LANES.items() if v[2] == uuid]
    final = read(pin(TIER1 / lane / 'receipt.json'))
    assert final['status'] == 'tier1_lane_completed_pending_independent_acceptance'
    assert final['lane'] == lane
    assert not any(x['gpu'] == uuid and x['pid'] != os.getpid() for x in gpu_rows())
    return final


def set_runtime(smoke, gpu_uuid, max_threads):
    if not smoke:
        assert os.environ.get('CUBLAS_WORKSPACE_CONFIG') == ':4096:8'
        idle_gpu(gpu_uuid)
    import numpy as np
    import torch
    torch.set_num_threads(max_threads)
    torch.set_num_interop_threads(1)
    torch.manual_seed(20261120)
    np.random.seed(20261120)
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device('cpu' if smoke else 'cuda:0')
    if smoke:
        assert os.environ.get('CUDA_VISIBLE_DEVICES') == '' and not torch.cuda.is_available()
    else:
        assert torch.cuda.is_available() and torch.cuda.device_count() == 1
        torch.cuda.set_device(device)
    record = dict(torch=str(torch.__version__), numpy=np.__version__, cuda=torch.version.cuda, visible_gpu=gpu_uuid,
                  cudnn=torch.backends.cudnn.version(), python=sys.version, device=str(device),
                  gpu_name=None if smoke else torch.cuda.get_device_name(device), cpu_threads=max_threads,
                  deterministic=torch.are_deterministic_algorithms_enabled(), tf32=False, autocast=False,
                  cublas_workspace=os.environ.get('CUBLAS_WORKSPACE_CONFIG'),
                  tie_break='grouped AP primary with legacy ordered AP recorded during scoring')
    return torch, device, record


def is_contact(model):
    return model['contact_head'] == 'True'


def build_model(model, prepared, p1, device):
    import torch
    import yaml
    checkpoint = checked(file_ref(model, 'checkpoint'))
    configfile = checked(file_ref(model, 'inference_config'))
    config = yaml.safe_load(configfile.read_text())
    assert config['model']['num_classes'] == 5
    assert bool((config.get('attention_contact') or {}).get('enabled')) == is_contact(model)
    assert (config.get('data') or {}).get('ss5_mapping', 'hegtc') == 'hegtc'
    assert not (config.get('turn_task') or {}).get('enabled', False)
    assert bool((config.get('attention_contact') or {}).get('include_rel_distance')) == (model['family'] == 'P2_relative_distance')
    pretrained = config.get('pretrained_checkpoint')
    refs = []
    if pretrained:
        if not Path(pretrained).is_absolute():
            pretrained = str((R.parents[2].parent / pretrained).resolve())
            assert Path(pretrained).is_relative_to(R.parents[2])
        init = pin(pretrained)
        bound = [x['pretrained_checkpoint'] for x in p1['jobs'] if x['pretrained_checkpoint']]
        if model['family'] in ('historical_P1', 'A4_tier1', 'P2_relative_distance'):
            assert init['sha256'] in {x['sha256'] for x in bound}
        config['pretrained_checkpoint'] = str(checked(init))
        refs.append(init)
    sys.path.insert(0, str(PREP / 'code'))
    for ref in prepared['code_files']:
        checked(ref)
    import ss_prediction.evaluate as native
    candidate = native.load_evaluation_model(config, checkpoint, device)
    state = torch.load(checkpoint, map_location='cpu', weights_only=False)
    saved = state.get('model_state_dict', state)
    loaded = candidate.state_dict()
    missing = [k for k, v in saved.items() if k not in loaded or v.shape != loaded[k].shape]
    assert not missing, (model['model'], missing[:20])
    assert all(torch.equal(loaded[k].detach().cpu(), v) for k, v in saved.items()), model['model']
    assert not candidate.training
    return candidate, config, native, refs, len(saved)


def evaluate_items(catalog, root, has_contact, limit):
    import numpy as np
    from ss_prediction.data.ss_dataset import SSDataset
    data = SSDataset(str(root), num_classes=5, max_length=1024, min_length=1, split='train',
                     val_ratio=0.0, test_ratio=0.0, seed=123, ss5_mapping='hegtc',
                     load_structures=has_contact, structure_source='structures_padded')
    assert set(data.indices) == set(range(len(catalog)))
    catalog = {int(x['source_row']): x for x in catalog}
    keys = sorted(idx for idx, row in catalog.items() if int(row[limit]))
    ds_lookup = {idx: side for side, idx in enumerate(data.indices)}

    def get(index):
        expected = catalog[index]
        sample = data[ds_lookup[index]]
        seq = sample['sequence']
        assert sample['protein_id'] == expected['target_id'] and sample['dataset_index'] == index
        full_length = int(expected['length'])
        window_length = int(expected['loader_padded_length'])
        assert len(seq) == window_length <= full_length
        if full_length == window_length:
            assert hashlib.sha256(seq.encode()).hexdigest() == expected['sequence_sha256']
        else:
            import h5py
            assert expected['cohort_family'] == 'public' and not has_contact and window_length == 1024
            with h5py.File(root / 'sequences.h5', 'r') as sequences:
                raw = sequences['sequences_varlen'][index]
            assert isinstance(raw, bytes) and len(raw) == full_length
            assert hashlib.sha256(raw).hexdigest() == expected['sequence_sha256']
            assert raw[:window_length].decode() == seq
        assert int(np.count_nonzero(sample['ss_labels'] >= 0)) == int(expected['valid_ss8_residues'])
        assert np.isin(sample['ss_labels'], (-1, 0, 1, 2, 3, 4)).all()
        return sample, expected

    return keys, get


def valid_pairs(sample, expected, scores):
    import numpy as np
    coordinates = np.asarray(sample['structure_coords'], dtype=np.float64)
    seq_len = sample['length']
    if coordinates.shape != (seq_len, 3):
        raise ValueError((sample['protein_id'], coordinates.shape))
    valid_nodes = np.isfinite(coordinates).all(axis=1) & (np.abs(coordinates).sum(axis=1) > 1e-6)
    assert int(valid_nodes.sum()) == int(expected['mapped_coordinate_residues'])
    i, j = np.triu_indices(seq_len, 6)
    keep = valid_nodes[i] & valid_nodes[j]
    i, j = i[keep], j[keep]
    delta = coordinates[i] - coordinates[j]
    positive = np.einsum('ij,ij->i', delta, delta) < 64.0
    probabilities = scores[i, j]
    assert np.isfinite(probabilities).all() and ((probabilities >= 0) & (probabilities <= 1)).all()
    return i.astype('uint16'), j.astype('uint16'), positive.astype('uint8'), probabilities


def records(native_model, native, values, has_contact):
    import numpy as np
    import torch
    sequences = [x[0]['sequence'] for x in values]
    lengths = [len(seq) for seq in sequences]
    with torch.inference_mode():
        results = native_model(sequences)
        logits = results['ss_logits'].float()
        assert logits.shape == (len(sequences), max(lengths), 5) and torch.isfinite(logits).all()
        if native_model.use_crf:
            sequence_mask = torch.arange(logits.shape[1], device=logits.device)[None, :] < torch.as_tensor(lengths, device=logits.device)[:, None]
            predictions = native_model.crf.decode(logits, mask=sequence_mask)
        else:
            predictions = logits.argmax(dim=-1).cpu().numpy()
        contacts = results['contact_probs'].float().cpu().numpy() if has_contact else None
        for i, ((sample, expected), seq_len) in enumerate(zip(values, lengths)):
            emissions = logits[i, :seq_len]
            calibration = (native.crf_sequence_marginals(native_model.crf, emissions)
                           if native_model.use_crf else torch.softmax(emissions, dim=-1))
            assert torch.isfinite(calibration).all()
            item = dict(
                target_id=sample['protein_id'], source_row=sample['dataset_index'], length=seq_len,
                full_source_length=int(expected['length']), observed_batch_max_length=max(lengths),
                truth=np.asarray(sample['ss_labels'], dtype='int8'), predicted=np.asarray(predictions[i][:seq_len], dtype='int8'),
                emissions=emissions.cpu().numpy(), calibration=calibration.float().cpu().numpy(),
            )
            if contacts is not None:
                assert contacts.shape == (len(sequences), max(lengths), max(lengths))
                item['pairs'] = valid_pairs(sample, expected, contacts[i, :seq_len, :seq_len])
            yield item


def flush_shard(output, part, values, contact):
    import numpy as np
    arrays = {k: np.asarray([row[k] for row in values])
              for k in ('target_id', 'source_row', 'length', 'full_source_length', 'observed_batch_max_length')}
    arrays['residue_offsets'] = np.concatenate(([0], np.cumsum(arrays['length'])))
    arrays.update({key: np.concatenate([row[key] for row in values]) for key in ('truth', 'predicted', 'emissions', 'calibration')})
    if contact:
        arrays['pair_offsets'] = np.concatenate(([0], np.cumsum([len(row['pairs'][0]) for row in values])))
        for i, name in enumerate(('pair_i', 'pair_j', 'pair_truth', 'pair_probability')):
            arrays[name] = np.concatenate([row['pairs'][i] for row in values])
    path = output / f'predictions_{part:04d}.npz'
    with path.open('xb') as stream:
        np.savez_compressed(stream, **arrays)
    return dict(asset=pin(path), targets=len(values), residues=int(arrays['residue_offsets'][-1]),
                valid_residues=int(np.count_nonzero(arrays['truth'] >= 0)),
                pairs=int(arrays['pair_offsets'][-1]) if contact else 0)


def infer(args):
    references, manifests, models, memberships = inputs()
    model, = [row for row in models if row['model'] == args.model]
    assert model['checkpoint_sha256']
    all_cases = [x for x in matrix(models, memberships) if x['model'] == args.model]
    cases = all_cases if args.cohort is None else [
        x for x in all_cases if x['cohort'] == args.cohort and x['batch_size'] == args.batch_size]
    assert cases
    smoke = args.cpu_smoke
    assert args.output.is_relative_to(OUT)
    assert not args.output.exists()
    if smoke:
        assert args.cohort is not None and len(cases) == 1
        assert args.smoke_target_id is not None or (args.smoke_targets is not None and 0 < args.smoke_targets <= 8)
        assert args.smoke_target_id is None or args.smoke_targets is None
    else:
        assert args.gpu_uuid and args.smoke_targets is None and args.smoke_target_id is None
    result = manifests[1]
    hdf5 = result['frozen_hdf5']
    esm_bind = read(pin(P1))
    esm_refs = [{k: x[k] for k in ('path', 'sha256')} for x in esm_bind['ESM_assets']]
    for r in esm_refs:
        path = checked(r)
        assert path.is_relative_to(os.environ['TORCH_HOME'])
    for cohort in {x['cohort'] for x in cases}:
        for entry in hdf5[cohort]:
            verified = checked({k: entry[k] for k in ('path', 'sha256')})
            assert verified.stat().st_size == entry['bytes']
    torch, device, runtime = set_runtime(smoke, args.gpu_uuid, args.cpu_threads)
    net, cfg, native, optional, n_tensors = build_model(model, manifests[2], esm_bind, device)
    args.output.mkdir(mode=0o700, parents=True)
    script = pin(__file__)
    input_refs = [script, *references, *esm_refs, *optional, file_ref(model, 'checkpoint'), file_ref(model, 'inference_config')]
    start = datetime.now().astimezone().isoformat()
    if not smoke:
        idle_gpu(args.gpu_uuid)
    outputs = []
    for case in cases:
        cid = case['cohort']
        case_dir = args.output / (cid + '_batch' + str(case['batch_size']))
        case_dir.mkdir(mode=0o700)
        case_catalog = [x for x in memberships if x['cohort'] == cid]
        paths = hdf5[cid]
        root = Path(paths[0]['path']).parent
        assert all(Path(p['path']).parent == root for p in paths)
        indices, get = evaluate_items(case_catalog, root, is_contact(model), case['length_policy'])
        assert len(indices) == case['targets']
        if smoke and args.smoke_target_id:
            indices = [idx for idx in indices if case_catalog[idx]['target_id'] == args.smoke_target_id]
            assert len(indices) == 1
        elif smoke:
            indices = indices[:args.smoke_targets]
        selected_ids = [case_catalog[idx]['target_id'] for idx in indices] if smoke else None
        truncated_windows = [idx for idx in indices if int(case_catalog[idx]['loader_padded_length']) < int(case_catalog[idx]['length'])]
        batch_size = case['batch_size']
        stored, shard = [], []
        for offset in range(0, len(indices), batch_size):
            values = [get(i) for i in indices[offset:offset + batch_size]]
            for item in records(net, native, values, is_contact(model)):
                shard.append(item)
                if len(shard) == 64:
                    stored.append(flush_shard(case_dir, len(stored), shard, is_contact(model)))
                    shard.clear()
        if shard:
            stored.append(flush_shard(case_dir, len(stored), shard, is_contact(model)))
        assert sum(x['targets'] for x in stored) == len(indices)
        outputs.append(dump(case_dir / 'receipt.json', dict(
            at_server=datetime.now().astimezone().isoformat(), status='CPU_smoke_only' if smoke else 'deterministic_GPU_raw_pending_independent_scoring',
            inputs=[*input_refs, *[{k: r[k] for k in ('path', 'sha256')} for r in paths]],
            scheduling_case=case, runtime=runtime, shards=stored, inference_target_count=len(indices),
            smoke_selected_target_ids=selected_ids,
            full_source_truncated_windows=[{k: case_catalog[i][k] for k in ('target_id', 'length', 'loader_padded_length')}
                                           for i in truncated_windows],
            public_window_scope='native SS-only inputs may use the frozen 1024-residue prefix; the full source is hash-verified',
            ss_decoder='CRF Viterbi' if net.use_crf else 'emission argmax',
            probability_type='CRF marginal' if net.use_crf else 'emission softmax',
            coordinate_truth='strict distance < 8 A, finite nonzero C-alpha coordinates, float64 squared distance, i < j and j-i >= 6',
            config=model['inference_config_sha256'], native_checkpoint_tensor_count=n_tensors,
            used_for_selection=False, GPU_inference=not smoke, scientifically_accepted=False,
        )))
    if not smoke:
        torch.cuda.synchronize()
    return dump(args.output / 'receipt.json', dict(
        start=start, at_server=datetime.now().astimezone().isoformat(), model=args.model, inputs=input_refs, outputs=outputs,
        status='CPU_smoke_only' if smoke else 'deterministic_GPU_raw_pending_independent_scoring',
        gpu_peak_reserved_bytes=None if smoke else torch.cuda.max_memory_reserved(), GPU_inference=not smoke,
        full_clean_metrics_completed=False, frozen_tables_published=False,
    ))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--plan', action='store_true')
    parser.add_argument('--model')
    parser.add_argument('--cohort')
    parser.add_argument('--batch-size', type=int, choices=(1, 2), default=1)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--gpu-uuid', choices=[x[2] for x in LANES.values()])
    parser.add_argument('--cpu-smoke', action='store_true')
    parser.add_argument('--smoke-targets', type=int)
    parser.add_argument('--smoke-target-id')
    parser.add_argument('--cpu-threads', type=int, choices=range(1, 9), default=4)
    args = parser.parse_args()
    if args.plan:
        assert not any((args.model, args.cohort, args.output, args.gpu_uuid, args.cpu_smoke))
        print(json.dumps(print_plan(), indent=2))
        return
    assert args.model and args.output
    print(infer(args), flush=True)


if __name__ == '__main__':
    main()
