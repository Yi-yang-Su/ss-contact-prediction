"""Independently recompute the clean reevaluation residue and contact metrics from raw shards."""
from argparse import ArgumentParser
from collections import Counter
from csv import DictReader
from datetime import datetime
import gzip
import json
from math import fsum, log, sqrt
import os
from pathlib import Path
import numpy as np

from run_clean_deterministic_reeval_20261205 import OUT
from replay_current_goal_with_A3_archived_common_support_remote import checked, dump, pin, read

TOLERANCE = 1e-12
RANGES = {'Short': (6, 11), 'Medium': (12, 23), 'Long': (24, None), 'All': (6, None)}
TOP = {'P_at_L': 1, 'P_at_L2': 2, 'P_at_L5': 5}
GROUPS = (0, 1, 0, 2, 2)
CLASS_STRINGS = {3: 'HEC', 5: 'HEGTC'}


def table(ref):
    p = checked(ref)
    opener = gzip.open if p.suffix == '.gz' else Path.open
    with opener(p, 'rt', newline='') as stream:
        return list(DictReader(stream, delimiter='\t'))


def combine(arrays):
    return np.add.reduce(np.asarray(arrays), axis=0)


def matrix(truth, predicted, n):
    values = Counter(zip(truth, predicted))
    return np.asarray([[values[i, j] for j in range(n)] for i in range(n)], dtype=np.int64)


def context_matrix(truth, predicted):
    table = np.zeros((15, 15), dtype=np.int64)

    def context(labels, row):
        cls = int(labels[row])
        group = GROUPS[cls]
        for neighbor in (row - 1, row + 1):
            if 0 <= neighbor < len(labels) and truth[neighbor] >= 0:
                next_group = GROUPS[int(labels[neighbor])]
                if next_group != group:
                    return 3 * cls + next_group
        return 3 * cls + group

    for row, label in enumerate(truth):
        if label >= 0:
            table[context(truth, row), context(predicted, row)] += 1
    return table


def t_events(truth, predicted):
    def boundaries(labels):
        values = np.r_[False, (labels == 3) & (truth >= 0), False]
        edges = np.flatnonzero(values[1:] != values[:-1])
        return list(zip(edges[::2], edges[1::2]))

    def match(which, where, tolerance):
        i = j = matches = 0
        while i < len(which) and j < len(where):
            a, b = which[i], where[j]
            if any(x < y - tolerance for x, y in zip(a, b)):
                i += 1
            elif any(y < x - tolerance for x, y in zip(a, b)):
                j += 1
            else:
                i += 1
                j += 1
                matches += 1
        return matches

    left, right = boundaries(truth), boundaries(predicted)
    return np.asarray([len(left), len(right), *[match(left, right, t) for t in range(3)]], dtype=np.int64)


def ss_counts(truth, predicted, probability):
    ok = truth >= 0
    y, p = truth[ok], predicted[ok]
    reduction = np.asarray(GROUPS)
    cm5 = matrix(y, p, 5)
    cm3 = matrix(reduction[y], reduction[p], 3)
    ctx = context_matrix(truth, predicted)
    bins = [[] for _ in range(15)]
    squares, nll = [], []
    clipped = 0
    floor = float(np.finfo(np.float32).tiny)
    for label, scores in zip(y, probability[ok]):
        winner = max(range(5), key=scores.__getitem__)
        confidence = float(scores[winner])
        bins[min(14, int(15 * confidence))].append((winner == label, confidence))
        squares.append(fsum((float(p) - (i == label))**2 for i, p in enumerate(scores)))
        true_probability = float(scores[label])
        clipped += int(true_probability < floor)
        nll.append(-log(max(floor, true_probability)))
    return dict(
        conf5=cm5, conf3=cm3, qseg_context=ctx, ece_count=np.array([len(group) for group in bins]),
        ece_correct=np.array([sum(v[0] for v in group) for group in bins]),
        ece_confidence=np.array([fsum(v[1] for v in group) for group in bins]),
        brier_sum=fsum(squares), nll_sum=fsum(nll), nll_clip_count=clipped,
        t_event=t_events(truth, predicted),
    )


def pair_counts(i, j, targets, scores, length):
    distances = j.astype(np.int64) - i
    for region, (low, high) in RANGES.items():
        eligible = (distances >= low)
        if high is not None:
            eligible &= (distances <= high)
        y, v = targets[eligible], scores[eligible]
        total = len(y)
        positive = int(y.sum())
        output = dict(distance_range=region, n_coordinate_pairs=total, n_positive_pairs=positive,
                      AP_grouped=None, AP_legacy=0.)
        output.update({metric: None for metric in TOP})
        output.update({f'{metric}_legacy': 0. for metric in TOP})
        if not total:
            yield output
            continue
        _, group_index, group_count = np.unique(v, return_inverse=True, return_counts=True)
        group_count = group_count[::-1]
        group_pos = np.bincount(group_index[y.astype(bool)], minlength=len(group_count))[::-1]
        running_groups = np.cumsum(group_count)
        running_positive = np.cumsum(group_pos)
        group_sum = fsum(float(a) * float(b) / float(c) for a, b, c in
                         zip(group_pos, running_positive, running_groups) if a)
        ordered = y[np.argsort(-v)]
        legacy_pos = np.cumsum(ordered, dtype=np.int64)
        output['AP_grouped'] = group_sum / positive if positive else 0.
        output['AP_legacy'] = fsum(float(legacy_pos[n]) / (n+1) for n in np.flatnonzero(ordered)) / positive if positive else 0.
        for metric, divisor in TOP.items():
            k = max(1, min(total, length // divisor))
            cutoff_group = next(a for a, count in enumerate(running_groups) if count >= k)
            used = int(running_groups[cutoff_group]) - k
            expected = int(running_positive[cutoff_group]) - used * int(group_pos[cutoff_group]) / int(group_count[cutoff_group])
            output[metric] = expected / k
            output[f'{metric}_legacy'] = int(legacy_pos[k-1]) / k
        yield output


def scores_from_matrix(value):
    cm = value.astype(np.int64)
    n = int(cm.sum())
    if n == 0:
        return None, None, None, []
    row, col = cm.sum(axis=1), cm.sum(axis=0)
    correct = int(cm.trace())
    rows = []
    for i, tp in enumerate(np.diag(cm)):
        total_truth, total_guess = int(row[i]), int(col[i])
        rows.append((int(tp) / total_guess if total_guess else 0., int(tp) / total_truth if total_truth else 0.,
                     2 * int(tp) / (total_truth + total_guess) if total_truth + total_guess else 0.))
    mcc_den = sqrt((n*n - sum(int(x)**2 for x in row)) * (n*n - sum(int(x)**2 for x in col)))
    mcc = (n*correct - sum(int(a)*int(b) for a, b in zip(row, col))) / mcc_den if mcc_den else 0.
    macro = fsum(x[2] for x in rows) / len(row)
    return correct / n, macro, mcc, rows


def information(mat):
    n = int(mat.sum())
    row, col = mat.sum(axis=1), mat.sum(axis=0)
    entropy = -fsum((int(x)/n)*log(int(x)/n) for x in row if x) if n else 0.
    if entropy <= 0:
        return None
    mi = fsum((int(x)/n)*log((int(x)*n)/(int(row[i])*int(col[j])))
              for (i, j), x in np.ndenumerate(mat) if x)
    return min(1.0, max(0.0, mi/entropy)),


def independent_summary(observations):
    cm = {suffix: combine([x['conf'+str(suffix)] for x in observations]) for suffix in (3, 5)}
    layout = {suffix: scores_from_matrix(contents) for suffix, contents in cm.items()}
    context = combine([x['qseg_context'] for x in observations])
    n = int(cm[5].sum())
    assert n == int(cm[3].sum()) == int(context.sum())
    true_events, pred_events, *tp_events = combine([x['t_event'] for x in observations])
    distortion = 0
    for (i, j), count in np.ndenumerate(context):
        ts, tc = divmod(i, 3)
        ps, pc = divmod(j, 3)
        if count and ts != ps:
            soft = GROUPS[ts] != GROUPS[ps] and tc == GROUPS[ps] and pc == GROUPS[ts]
            distortion += int(count)*(1 if soft else 4)
    info = information(cm[5])
    cal = [fsum(float(x['ece_confidence'][i]) for x in observations) -
           sum(int(x['ece_correct'][i]) for x in observations) for i in range(15)]
    return dict(
        n_targets=len(observations), n_valid_residues=n, Q3=layout[3][0], Q5=layout[5][0],
        SS3_fixed_macro_F1=layout[3][1], SS5_fixed_macro_F1=layout[5][1],
        Qinf=info[0] if info else None, Qseg=1 - distortion/(4*n) if n else None, MCC=layout[5][2],
        ECE=fsum(map(abs, cal))/n if n else None,
        Brier=fsum(x['brier_sum'] for x in observations)/n if n else None,
        NLL=fsum(x['nll_sum'] for x in observations)/n if n else None,
        NLL_clipped_residues=sum(x['nll_clip_count'] for x in observations),
        n_true_T_events=true_events, n_predicted_T_events=pred_events,
        **{f'T_event_F1_d{d}': 2*int(matches)/(int(true_events)+int(pred_events))
           if true_events+pred_events else None for d, matches in enumerate(tp_events)},
    ), cm, layout


def independent_contact(observations):
    seen = tuple(x for x in observations if x['n_coordinate_pairs'])
    result = dict(
        n_targets=len(observations), n_valid_proteins=len(seen),
        n_valid_pairs=sum(x['n_coordinate_pairs'] for x in seen),
        n_pos_pairs=sum(x['n_positive_pairs'] for x in seen),
        n_zero_positive_buckets=sum(x['n_positive_pairs'] == 0 for x in seen),
    )
    for name in ('AP_grouped', *TOP):
        result[name] = fsum(x[name] for x in seen)/len(seen) if seen else None
    for name in ('AP_legacy', *(f'{k}_legacy' for k in TOP)):
        result[name] = fsum(x[name] for x in observations)/len(observations)
    return result


def wanted(x, subset, purpose):
    if subset == 'original':
        return True
    assert purpose != 'E11_padded_batch_sensitivity'
    indicators = {
        'common_369_or_2869': 'pair_eligible',
        'additional_769_1024': 'supplemental_long',
        'exact_dedup': 'exact_dedup_representative',
        'strict_non_overlapping': 'strict_non_overlapping',
    }
    return x[indicators.get(subset, subset)] == '1'


def run(score_path, output):
    assert os.environ['CUDA_VISIBLE_DEVICES'] == ''
    assert score_path.is_relative_to(OUT) and output.is_relative_to(OUT)
    score = pin(score_path)
    envelope = read(score)
    raw_ref, = [x for x in envelope['inputs'] if Path(x['path']).name == 'receipt.json']
    raw = read(raw_ref)
    cat_ref, = [x for x in envelope['inputs'] if Path(x['path']).name == 'C2_C3_exact_target_memberships.tsv']
    colony = {x['target_id']: x for x in table(cat_ref) if x['cohort'] == envelope['cohort']}
    outputs = {Path(x['path']).name: x for x in envelope['outputs']}
    reported_ss = {x['target_id']: x for x in table(outputs['ss_per_target_counts.tsv.gz'])}
    reported_pair = {}
    if 'contact_per_target.tsv.gz' in outputs:
        reported_pair = {(x['target_id'], x['distance_range']): x for x in table(outputs['contact_per_target.tsv.gz'])}
    checks = Counter()
    maxima = Counter()

    def verify(value, expected, endpoint):
        checks[endpoint] += 1
        if isinstance(value, np.ndarray):
            assert np.asarray(expected).shape == value.shape
            if value.dtype.kind in ('i', 'u'):
                assert np.array_equal(value, expected), endpoint
            else:
                delta = float(np.max(np.abs(value - expected)))
                maxima[endpoint] = max(maxima[endpoint], delta)
                assert delta <= TOLERANCE, (endpoint, delta)
        elif value is None:
            assert expected in (None, ''), (endpoint, expected)
        elif isinstance(value, (np.integer, int)):
            assert int(value) == int(expected), (endpoint, value, expected)
        else:
            delta = abs(float(value) - float(expected))
            maxima[endpoint] = max(maxima[endpoint], delta)
            assert delta <= TOLERANCE, (endpoint, delta)

    residues, pair = {}, {}
    seen_rows = []
    for item in raw['shards']:
        with np.load(checked(item['asset']), allow_pickle=False) as data:
            for idx, label in enumerate(data['target_id']):
                key = str(label)
                assert key not in residues and key in colony
                assert int(data['source_row'][idx]) == int(colony[key]['source_row'])
                a, b = data['residue_offsets'][idx:idx+2]
                truth, predicted, prob = (data[name][a:b] for name in ('truth', 'predicted', 'calibration'))
                counts = ss_counts(truth, predicted, prob)
                for name, value in counts.items():
                    recorded = reported_ss[key][name]
                    verify(value, json.loads(recorded) if isinstance(value, np.ndarray) else recorded, name)
                residues[key] = counts
                seen_rows.append(key)
                if 'pair_offsets' in data.files:
                    p, q = data['pair_offsets'][idx:idx+2]
                    arrays = [data[name][p:q] for name in ('pair_i', 'pair_j', 'pair_truth', 'pair_probability')]
                    for row in pair_counts(*arrays, int(b-a)):
                        region = row.pop('distance_range')
                        for name, value in row.items():
                            verify(value, reported_pair[key, region][name], name)
                        pair[key, region] = row
    assert set(residues) == set(reported_ss) and set(pair) == set(reported_pair)
    assert len(seen_rows) == envelope['inference_targets'] == raw['inference_target_count']
    scope = raw['scheduling_case']
    subset_expected = {'original'}
    for key in seen_rows:
        for label in ('common_369_or_2869', 'additional_769_1024', 'exact_dedup', 'strict_non_overlapping',
                      'A1_25pct_CATH', 'A1_25pct_AFDB', 'A1_25pct_union'):
            if scope['purpose'] == 'E11_padded_batch_sensitivity':
                continue
            family = colony[key]['cohort_family']
            if label in ('common_369_or_2869', 'additional_769_1024') and family != 'frozen_main':
                continue
            if label == 'exact_dedup' and family != 'public':
                continue
            if label == 'strict_non_overlapping' and family != 'quarterly':
                continue
            if wanted(colony[key], label, scope['purpose']):
                subset_expected.add(label)
    summary_rows = table(outputs['ss_summary.tsv'])
    assert {row['subset'] for row in summary_rows} == subset_expected
    cp = table(outputs['ss_per_class_and_confusion.tsv'])
    assert len(cp) == len(subset_expected)*(25+9+5+3)
    for row in summary_rows:
        names = [key for key in seen_rows if wanted(colony[key], row['subset'], scope['purpose'])]
        metrics, matrices, summaries = independent_summary([residues[key] for key in names])
        for name, observed in metrics.items():
            verify(observed, row[name], name)
        cls_rows = [x for x in cp if x['subset'] == row['subset']]
        for cls in cls_rows:
            size = int(cls['label_space'])
            code = CLASS_STRINGS[size]
            i = code.index(cls['true_label'])
            cm = matrices[size]
            support = int(cm[i].sum())
            verify(support, cls['support'], 'support')
            if cls['kind'] == 'confusion':
                j = code.index(cls['predicted_label'])
                verify(cm[i, j], cls['count'], 'confusion_count')
                verify(cm[i, j] / support if support else None, cls['row_proportion'], 'row_proportion')
            else:
                summary = summaries[size][3]
                for name, value in zip(('precision', 'recall', 'f1'), summary[i] if summary else (None, None, None)):
                    verify(value, cls[name], name)
    if pair:
        pair_summary = table(outputs['contact_summary.tsv'])
        assert len(pair_summary) == len(subset_expected)*len(RANGES)
        for row in pair_summary:
            region = row['distance_range']
            data = [pair[key, region] for key in seen_rows if wanted(colony[key], row['subset'], scope['purpose'])]
            for name, observed in independent_contact(data).items():
                verify(observed, row[name], name)
    diff = max(maxima.values(), default=0.)
    assert diff <= TOLERANCE
    smoke = raw['status'] == 'CPU_smoke_only'
    return dump(output, dict(
        at_server=datetime.now().astimezone().isoformat(),
        status='CPU_smoke_independent_metric_readback_verified' if smoke else 'clean_GPU_prediction_cell_independent_metric_readback_verified',
        inputs=[pin(__file__), score, raw_ref, cat_ref, *[x['asset'] for x in raw['shards']], *envelope['outputs']],
        model=envelope['model'], cohort=envelope['cohort'], inference_targets=len(seen_rows),
        maximum_abs_float_difference=diff, absolute_float_tolerance=TOLERANCE, exact_integer_counts_checked=True,
        comparisons=checks, max_absolute_by_metric=maxima, scientific_acceptance='pending', full_C2_freeze=False,
    ))


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--scores', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    print(run(args.scores, args.output))
