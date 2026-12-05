"""Independent D33 integer-metadata audit; no signal/tensor/production import."""
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / 'reports/pub_01/s03/incremental_continuity'


def load(relative):
    path = REPORTS / relative
    raw = path.read_bytes()
    return json.loads(raw), dict(path=str(path), sha256=hashlib.sha256(raw).hexdigest())


def personal_geometry(rows):
    # Enumerate each physical span and its contributing native indices, then
    # union per optimizer batch and record. Independent of D33's interval formula.
    spans = []
    valid = 0
    for rid, row in enumerate(rows):
        n = row['common_samples']
        native_count = (n - 192) // 96 + 1
        last_valid_exclusive = (native_count - 1) * 96 + 191
        for start in range(0, n - 511, 6):
            valid += max(0, min(start + 512, last_valid_exclusive) - max(1, start))
            spans.append((rid, start, native_count))
    encoded = 0
    for first in range(0, len(spans), 8):
        used = set()
        for rid, start, native_count in spans[first:first + 8]:
            # Wide local search with explicit positive-Hann intersection test.
            for index in range(max(0, start // 96 - 2), min(native_count, (start + 511) // 96 + 2)):
                left, right = index * 96 + 1, index * 96 + 190
                if left <= start + 511 and right >= start:
                    used.add((rid, index))
        encoded += len(used)
    return dict(physical512_spans=len(spans), nominal_target_points=len(spans)*512,
                valid_target_points=valid, native192_windows=encoded,
                native192_input_sample_times=encoded*192,
                native_forward_batches=math.ceil(len(spans)/8))


def prediction_geometry(rows, total):
    counts = defaultdict(int)
    for row in rows:
        n = row['common_samples']
        nw = (n - 192) // 96 + 1
        offset = row['offset']
        assert 0 <= offset and offset + nw <= total
        counts['T_retained_windows'] += nw
        for first in range(offset//64*64, offset+nw, 64):
            counts['T_calls'] += 1
            counts['T_input_windows'] += min(64, total-first)
        for first in range(0, n, 4096):
            counts['W_calls'] += 1
            counts['W_input_sample_times'] += min(n, first+4096+124)-max(0, first-124)
    answer = {key: 3*value for key, value in counts.items()}
    answer.update(T_model_records=3*len(rows), W_model_records=3*len(rows),
                  T_input_sample_times=answer['T_input_windows']*192,
                  EEG_reads=len(rows), target_reads=len(rows))
    return answer


def main():
    inv, iref = load('personal_transformer_control/run01/INPUTS.json')
    folds, fref = load('crossfit_output/run01/FOLD_AND_BUDGET_CANDIDATE_V2.json')
    held = {row['source_family'] for row in folds['folds'][0]['families']}
    shared = [row for row in inv['phases']['train'] if row['source_family'] not in held]
    personal = {s: [r for r in inv['personal_train'][s] if r['source_family'] not in held]
                for s in inv['subjects']}
    cal = [r for s in inv['subjects'] for r in inv['personal_train'][s] if r['source_family'] in held]
    assert len(shared) == 282 and sum(map(len, personal.values())) == 220 and len(cal) == 85
    geometries = {s: personal_geometry(rows) for s, rows in personal.items()}
    total = {key: sum(row[key] for row in geometries.values()) for key in next(iter(geometries.values()))}
    assert total['physical512_spans'] == 2087386 and total['native_forward_batches'] == 260942
    ng = sum((r['common_samples'] - 320)//32+1 for r in shared)
    assert ng == 502621 and math.ceil(ng/32) == 15707
    gate = defaultdict(int)
    for row in cal:
        n = row['common_samples']; stop = ((n-192)//96)*96+191
        gate['windows'] += n//512
        gate['supervised_valid_points'] += sum(max(0, min(a+512, stop)-max(a, 1)) for a in range(0, n-511, 512))
        gate['I_statistics_points'] += stop-1
        gate['H_statistics_points'] += stop-2
    assert gate['windows'] == 8938 and math.ceil(gate['windows']/64) == 140
    gate.update(updates=18*5*140, valid_presentations=18*5*gate['supervised_valid_points'])
    result = dict(passed=True, scope='integer metadata only; no validation of neural outputs',
                  inputs=[iref, fref], source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  held_families=sorted(held), shared_records=len(shared), personal_records=220,
                  calibration_records=len(cal), personal_per_seed_epoch=geometries,
                  total_personal_per_seed_epoch=total, gate=dict(gate),
                  predictions=dict(CAL=prediction_geometry(cal, 252454),
                                   VAL=prediction_geometry(inv['phases']['val'], 30500)),
                  expert_updates=3*77*math.ceil(ng/32)+3*(14+3)*total['native_forward_batches'],
                  new_NN_calls=0, new_optimizer_updates=0, signal_or_tensor_decodes=0)
    assert result['expert_updates'] == 16936359 and gate['updates'] == 12600
    output = REPORTS / 'source_held_reliability/run01/COORDINATOR_GEOMETRY.json'
    with output.open('x', encoding='utf-8') as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2); stream.write('\n')
    print(json.dumps({k: result[k] for k in ['passed', 'total_personal_per_seed_epoch', 'gate', 'predictions', 'expert_updates']}))


if __name__ == '__main__':
    main()
