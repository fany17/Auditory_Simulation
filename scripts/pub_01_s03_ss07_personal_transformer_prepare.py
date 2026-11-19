"""D29 exact metadata/asset intake and bounded engineering freeze, zero NN."""
from collections import defaultdict
import math
from pathlib import Path
import sys

import numpy as np

import pub_01_s03_ss07_personal_transformer_core as c


def count_budget(rows, batch):
    counts = [(r['common_samples'] - c.FRAME) // c.HOP + 1 for r in rows]
    ends = np.cumsum(counts)
    windows = int(ends[-1])
    native_inputs = 0
    masked = 0
    offset = 0
    for row, count in zip(rows, counts):
        starts = np.arange(count, dtype=np.int64) * c.HOP
        stop = (c.native_count(row) - 1) * c.NATIVE_HOP + c.NATIVE - 1
        # Original Hann-positive physical support is [1, stop).
        valid = np.maximum(0, np.minimum(starts + c.FRAME, stop) - np.maximum(starts, 1))
        masked += int(np.sum(c.FRAME - valid))
        # Split this record at the exact global personal optimizer boundaries.
        first = 0
        while first < count:
            last = min(count, first + batch - ((offset + first) % batch))
            low = max(0, math.ceil((int(starts[first]) - 190) / c.NATIVE_HOP))
            high = min(c.native_count(row) - 1, (int(starts[last - 1]) + 510) // c.NATIVE_HOP)
            native_inputs += high - low + 1
            first = last
        offset += count
    return dict(records=len(rows), physical512_spans=windows, batch_size=batch,
                optimizer_updates=math.ceil(windows / batch), tail=windows % batch or batch,
                nominal_target_points=windows * c.FRAME,
                valid_target_points=windows * c.FRAME - masked,
                Hann_undefined_target_presentations=masked,
                native192_windows=native_inputs,
                native192_input_sample_times=native_inputs * c.NATIVE,
                unique_record_sample_times=sum(r['common_samples'] for r in rows))


def main():
    c.need(not (c.ROOT / 'INPUTS.json').exists(), 'Fresh D29 intake only')
    inv = c.read(c.D27 / 'INVENTORY.json')
    old = c.read(c.D8 / 'PROTOCOL.json')
    train, val = inv['phase_records']['train'], inv['phase_records']['val']
    names = inv['subjects']
    c.need(len(train) == 426 and len(val) == len(names) == 49, 'Original authorized cohort')
    c.need(all(r['phase'] == 'train' for r in train) and all(r['phase'] == 'val' for r in val), 'No test loader')
    c.need([r['record'] for r in val] == [r['record'] for r in old['records']['val']], 'Same ordered VAL records')
    c.need(sum(c.native_count(r) for r in val) == 30500, 'Original native192 VAL grid')
    c.need(all(r['offset'] == o['offset'] and c.native_count(r) == o['windows']
               for r, o in zip(val, old['records']['val'])), 'Original global VAL offsets')
    personal = {name: [r for r in train if r['subject'] == name] for name in names}
    c.need(sum(map(len, personal.values())) == 305, 'Exact D27 personal TRAIN records')
    c.need(all({r['record'] for r in rows}.isdisjoint({v['record'] for v in val})
               and all(r['subject'] == name and r['phase'] == 'train' for r in rows)
               for name, rows in personal.items()), 'Personal TRAIN/VAL separation')
    mask = c.read(c.MASK)
    c.need(mask['prediction_independent'] and mask['eligible_blocks'] == 752
           and mask['records'] == [r['record'] for r in val], 'Same fixed 752-block endpoint')
    pins = [c.D27 / 'INVENTORY.json', c.D27 / 'PROTOCOL_V04.json', c.D8 / 'PROTOCOL.json',
            c.P / 'FINETUNE_PROTOCOL.json', c.P / 'INCREMENTAL_PROTOCOL.json', c.MASK,
            c.NORM, c.MODEL_SOURCE, c.CONFIG,
            c.D27 / 'author/util.py', c.D27 / 'author/cyclic_scheduler.py']
    references = {}
    for seed in c.SEEDS:
        cp = c.P / f'finetune/native_P_seed{seed}/best_validation.pt'
        expected = old['checkpoints'][str(seed)]
        c.need(c.sha(cp) == expected['checkpoint_sha256'], 'Reviewed existing complete FT weight')
        folder = c.D8 / f'seed{seed}'
        for name in ('TRAIN_TRANSFORMS.npz', 'Ccap_lambda0.01_COEFFICIENTS.npz',
                     'P_FT_BASELINE.json', 'Ccap_lambda0.01_METRICS.json', 'FT_VAL_BRIDGE.json'):
            pins.append(folder / name)
        pins += [cp, cp.with_name('completed.json')]
        references[str(seed)] = dict(checkpoint=str(cp), checkpoint_sha256=c.sha(cp),
                                    existing_shared_metrics=str(folder / 'Ccap_lambda0.01_METRICS.json'),
                                    train_transform=str(folder / 'TRAIN_TRANSFORMS.npz'),
                                    coefficient=str(folder / 'Ccap_lambda0.01_COEFFICIENTS.npz'))
    inputs = {path: value for path, value in inv['inputs'].items()}
    for seed in c.SEEDS:
        for name in ('val_latent.npy', 'val_P.npy'):
            path = c.D8 / f'seed{seed}' / name
            inputs[str(path)] = c.stamp(path)
    c.need(all(c.stamp(p) == v for p, v in inputs.items()), 'Actual existing data/cache identities')
    budgets = {str(batch): {name: count_budget(rows, batch) for name, rows in personal.items()}
               for batch in (8, 64)}
    totals = {}
    for batch, people in budgets.items():
        totals[batch] = {key: sum(p[key] for p in people.values()) for key in
                         ('records', 'physical512_spans', 'optimizer_updates', 'nominal_target_points',
                          'valid_target_points', 'Hann_undefined_target_presentations', 'native192_windows',
                          'native192_input_sample_times', 'unique_record_sample_times')}
    c.need((totals['8']['records'], totals['8']['physical512_spans'], totals['8']['optimizer_updates'])
           == (305, 2846186, 355800), 'Exact D27 segment and B8-update geometry')
    c.publish(c.ROOT / 'INPUTS.json', dict(
        scientific_status='REPEATED_SOURCE_TRAIN_VAL_DEVELOPMENT_ONLY', task='PUB-01-S03_SS07',
        patient_data='FORBIDDEN', phases=dict(train=train, val=val), personal_train=personal,
        subjects=names, seeds=c.SEEDS, inputs=inputs, assets={str(p): c.sha(p) for p in pins},
        references=references, VAL_native_windows=30500, VAL_blocks=752,
        precision=dict(FP32_native=True, FP64_Ccap_and_Hann=True, TF32_matmul=False, TF32_cudnn=True),
        physical_grid=dict(frame=512, hop=6), native_grid=dict(frame=192, hop=96),
        budgets=budgets, totals_per_seed_all49_pass=totals,
        native_horizon_maximum_samples_each_side=190, SeaWave_horizon_samples_each_side=124,
        Ccap_history_inputs=0, fallback='Original first4 native windows, start<384',
        shared_dropout_per_unique_record_native_window_within_optimizer_batch=True,
        old_test_or_external_reads=0, new_training_fits=0,
        runtime=dict(python=sys.version), source_weight_hashes_only_not_new_data_hash_audit=True))
    sources = [Path(__file__), Path(c.__file__), c.ROOT / 'input/pub_01_s03_ss07_personal_transformer_engineering.py',
               c.ROOT / 'ENGINEERING_PLAN.md']
    c.publish(c.ROOT / 'ENGINEERING_PROTOCOL_V01.json', dict(
        frozen=True, inputs_sha256=c.sha(c.ROOT / 'INPUTS.json'),
        sources={str(p): c.sha(p) for p in sources},
        caps=dict(native192_input_windows=92200, optimizer_updates=12, wall_seconds=1200,
                  CPU_threads=4, RSS_GiB=16, CUDA_reserved_GiB=16, new_root_GiB=8, SATA_reserve_GiB=64),
        tolerances=dict(raw_wave=1e-6, latent=1e-5, block_r_MSE=1e-4,
                        FP64_formula=1e-10, deterministic_fusion_gradient=1e-5),
        formal_fits_performed=0, new_assets=False, old_test_external=False))
    print(totals, flush=True)


if __name__ == '__main__':
    main()
