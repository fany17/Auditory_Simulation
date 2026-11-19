"""D29 one personal fit from frozen FT+Ccap, physical512/B8, no auto retry."""
import argparse
import copy
import os
from pathlib import Path
import random
import sys
import time
import traceback

import numpy as np
import torch

import pub_01_s03_ss07_personal_transformer_core as c

WALL_START = time.monotonic()
CPU_START = time.process_time()


def verify(require_review=True):
    path = c.ROOT / 'PROTOCOL_V01.json'
    p = c.read(path)
    c.need(p['frozen'] and p['task'] == 'PUB-01-S03_SS07'
           and p['patient_data'] == 'FORBIDDEN', 'Only this public personal-control matrix')
    c.need(p['settings'] == dict(frame=512, hop=6, batch=8, epochs=21, patience=5,
                               lr=1e-5, weight_decay=.01), 'Exact frozen personal budget')
    for file, digest in p['sources'].items():
        c.need(c.sha(file) == digest, 'Frozen formal source drift: ' + file)
    c.need(c.sha(c.ROOT / 'INPUTS.json') == p['inputs_sha256'], 'Frozen actual cohort')
    for file, digest in p['engineering'].items():
        c.need(c.sha(file) == digest and c.read(file).get('passed', True), 'Actual engineering evidence')
    if require_review:
        review = c.read(c.ROOT / 'FORMAL_EXECUTION_REVIEW.json')
        c.need(review['passed'] and review['protocol_sha256'] == c.sha(path), 'Independent actual-source execution review')
    return p


def formal_guard(p):
    c.guard()
    c.need(torch.cuda.max_memory_reserved() <= p['resources']['worker_CUDA_reserved_GiB'] * 1024**3,
           'Formal CUDA per-worker cap')
    size = sum(q.stat().st_size for q in c.ROOT.rglob('*') if q.is_file())
    c.need(size <= p['resources']['root_cap_GiB'] * 1024**3, 'Formal SATA root cap')


def clone_network(model):
    return {k: v.detach().cpu().clone() for k, v in model.network.state_dict().items()}


def rng_state():
    n = np.random.get_state()
    return dict(python=random.getstate(), numpy=dict(name=n[0], values=n[1].tolist(),
                position=n[2], has_gauss=n[3], cached_gaussian=n[4]),
                torch_cpu=torch.get_rng_state(), torch_CUDA=torch.cuda.get_rng_state_all())


def scheduler_state(obj):
    def pure(value):
        if isinstance(value, np.ndarray):
            return dict(numpy_array=value.tolist(), dtype=str(value.dtype))
        if isinstance(value, np.generic):
            return value.item()
        if isinstance(value, list):
            return [pure(v) for v in value]
        if isinstance(value, tuple):
            return tuple(pure(v) for v in value)
        if isinstance(value, dict):
            return {k: pure(v) for k, v in value.items()}
        return value
    excluded = {'optimizer', 'policy_fn', 'eta_on_restart_cb', 'eta_on_iteration_cb'}
    return {k: pure(v) for k, v in vars(obj).items() if k not in excluded}


def atomic_checkpoint(path, payload):
    temp = path.with_suffix(path.suffix + '.writing')
    with temp.open('wb') as stream:
        torch.save(payload, stream)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temp, path)


def immutable_checkpoint(path, payload):
    with path.open('xb') as stream:
        torch.save(payload, stream)
        stream.flush()
        os.fsync(stream.fileno())


def validate(model, signals, row, mask, counters):
    pred, cost = c.predict_record(model, signals, row)
    for key, value in cost.items():
        counters[key] = counters.get(key, 0) + value
    _, target = signals.raw(row)
    return c.scores(pred, row, target, mask)


def fit(seed, subject):
    p = verify()
    inv = c.read(c.ROOT / 'INPUTS.json')
    c.need(seed in c.SEEDS and subject in inv['subjects'], 'An existing frozen case key')
    me = c.identity()
    registered = c.read(c.ROOT / f'workers/{seed}_{subject}_PROCESS.json')
    c.need(all(me[k] == registered[k] for k in ('pid', 'uid', 'startticks')), 'This is the registered actual training worker')
    c.need(me['GPU'] == registered['GPU'], 'Registered physical GPU UUID')
    c.inputs_unchanged(inv)
    cpus = p['resources']['CPU_affinity_pool']
    slot = registered['slot']
    affinity = cpus[slot*4:slot*4+4]
    c.need(len(affinity) == 4, 'Four fixed CPU affinity slots per worker')
    os.sched_setaffinity(0, affinity)
    c.configure(seed, 'cuda:0')
    folder = c.ROOT / f'fits/seed{seed}/{subject}'
    folder.mkdir(parents=True, exist_ok=False)
    model = c.Strong(seed, 'cuda:0')
    signals = c.Signals('cuda:0')
    rows = inv['personal_train'][subject]
    val = [r for r in inv['phases']['val'] if r['subject'] == subject]
    c.need(len(val) == 1 and all(r['phase'] == 'train' and r['subject'] == subject for r in rows),
           'Own personal TRAIN and own single VAL record only')
    val = val[0]
    mask = [b for b in c.read(c.MASK)['blocks'] if b['record'] == val['record']]
    grid = c.Grid(rows, signals, frame=512, hop=6, batch=8)
    expected = inv['budgets']['8'][subject]
    c.need((grid.windows, grid.batches) == (expected['physical512_spans'], expected['optimizer_updates']),
           'Exact original D27 personal grid and tail')
    opt = torch.optim.AdamW(model.network.parameters(), lr=1e-5, weight_decay=.01)
    author = c.module_at('d29_frozen_author_scheduler', c.D27 / 'author/cyclic_scheduler.py')
    sched = author.CyclicLRWithRestarts(opt, batch_size=8, epoch_size=grid.windows,
        restart_period=10, t_mult=1.2, policy='cosine', min_lr=1e-7)
    state = dict(seed=seed, subject=subject, process=me, protocol_sha256=c.sha(c.ROOT / 'PROTOCOL_V01.json'),
                 initial_checkpoint_sha256=inv['references'][str(seed)]['checkpoint_sha256'],
                 fixed_Ccap_sha256=c.sha(inv['references'][str(seed)]['coefficient']),
                 fixed_TRAIN_transforms_sha256=c.sha(inv['references'][str(seed)]['train_transform']),
                 epoch=0, next_step=0, updates=0, best_epoch=-1, stale=0, history=[],
                 training=dict(physical512_spans=0, nominal_target_points=0, valid_target_points=0,
                               native192_windows=0, native192_input_sample_times=0, native_forward_batches=0),
                 validation={}, partial_loss=0., partial_windows=0,
                 formal_fit=True, old_test_external_reads=0, engineering_weights_reused=False,
                 CPU_affinity=affinity, population_or_Ccap_refit=False)
    first = validate(model, signals, val, mask, state['validation'])
    reference = c.read(inv['references'][str(seed)]['existing_shared_metrics'])['metrics']['segments']
    reference = {(r['record'], r['start']): r for r in reference if r['subject'] == subject}
    c.need(len(reference) == len(first['blocks']) and all(
        abs(b[k]-reference[(b['record'], b['start'])][k]) <= p['incumbent_block_absolute_tolerance']
        for b in first['blocks'] for k in ('r', 'MSE')), 'Each personal epoch-minus1 reproduces actual shared FT+Ccap')
    best_weights = clone_network(model)
    state.update(best_score=first['r'], best_metrics=first)
    c.publish(folder / 'EPOCH_MINUS1.json', dict(epoch=-1, updates=0, passed=True, **first,
              block_max_abs={k:max(abs(b[k]-reference[(b['record'], b['start'])][k]) for b in first['blocks'])
                             for k in ('r','MSE')},
              source_checkpoint_sha256=state['initial_checkpoint_sha256'],
              Ccap_sha256=state['fixed_Ccap_sha256'], validation_cost=dict(state['validation'])))

    def persist(final=False):
        formal_guard(p)
        payload = dict(state, model=clone_network(model), optimizer=opt.state_dict(),
                       scheduler=scheduler_state(sched), RNG=rng_state(),
                       actual_elapsed_seconds=time.monotonic()-WALL_START,
                       actual_CPU_seconds=time.process_time()-CPU_START,
                       selected_external='SELECTED.pt' if final else None,
                       final_state_complete=final)
        if not final:
            payload['best_model'] = best_weights
        atomic_checkpoint(folder / 'CURRENT.pt', payload)
        c.update(folder / 'STATUS.json', dict(seed=seed, subject=subject, epoch=state['epoch'],
                 next_step=state['next_step'], updates=state['updates'], best_epoch=state['best_epoch'],
                 training=state['training'], elapsed_seconds=time.monotonic()-WALL_START,
                 process=me, actual_started=True))

    persist()
    for epoch in range(21):
        if state['stale'] >= 5:
            break
        model.train()
        sched.step()
        before = dict(state['training'])
        state.update(epoch=epoch, next_step=0, partial_loss=0., partial_windows=0)
        for step in range(grid.batches):
            opt.zero_grad(set_to_none=True)
            prediction, target, valid, account = c.physical_batch(model, grid, step)
            loss = c.mixed_loss(prediction, target, valid)
            c.need(bool(torch.isfinite(loss)), 'Finite fixed mixed physical objective')
            loss.backward()
            gradients = [v.grad for v in model.network.parameters()]
            c.need(all(v is not None for v in gradients) and bool(torch.stack([v.isfinite().all() for v in gradients]).all()),
                   'Finite complete native network gradients')
            opt.step()
            sched.batch_step()
            for key, value in account.items():
                state['training'][key] += value
            state['updates'] += 1
            state['next_step'] = step+1
            state['partial_loss'] += float(loss.detach()) * account['physical512_spans']
            state['partial_windows'] += account['physical512_spans']
            if state['updates'] % 100 == 0:
                c.update(folder / 'STATUS.json', dict(seed=seed, subject=subject, epoch=epoch,
                         updates=state['updates'], next_step=step+1, process=me,
                         elapsed_seconds=time.monotonic()-WALL_START,
                         native192_windows=state['training']['native192_windows']))
            if state['updates'] % 2048 == 0:
                persist()
        observed = {k: state['training'][k]-before[k] for k in state['training']}
        c.need(state['partial_windows'] == grid.windows and state['updates'] == (epoch+1)*grid.batches,
               'Actual complete sequential pass and original optimizer count')
        for key in ('physical512_spans','nominal_target_points','valid_target_points',
                    'native192_windows','native192_input_sample_times'):
            c.need(observed[key] == expected[key], 'Actual vs frozen per-pass accounting: '+key)
        current = validate(model, signals, val, mask, state['validation'])
        if current['r'] > state['best_score']:
            best_weights = clone_network(model)
            state.update(best_score=current['r'], best_epoch=epoch, best_metrics=current, stale=0)
        else:
            state['stale'] += 1
        row = dict(epoch=epoch, r=current['r'], MSE=current['MSE'], updates=state['updates'],
                   train_objective=state['partial_loss']/grid.windows, stale=state['stale'],
                   complete_pass_accounting=observed, elapsed_seconds=time.monotonic()-WALL_START)
        state['history'].append(row)
        state.update(epoch=epoch+1, next_step=0, partial_loss=0., partial_windows=0)
        persist()
        c.publish(folder / f'EPOCH_{epoch:03}.json', row)
        print(c.read(folder / f'EPOCH_{epoch:03}.json'), flush=True)
    immutable_checkpoint(folder / 'SELECTED.pt', dict(model=best_weights, seed=seed, subject=subject,
        epoch=state['best_epoch'], protocol_sha256=state['protocol_sha256'],
        fixed_Ccap_sha256=state['fixed_Ccap_sha256'],
        fixed_TRAIN_transforms_sha256=state['fixed_TRAIN_transforms_sha256']))
    selected_sha = c.sha(folder / 'SELECTED.pt')
    state['selected_checkpoint_sha256'] = selected_sha
    persist(final=True)
    c.publish(folder / 'SELECTED_VAL.json', state['best_metrics'])
    end = dict(passed=True, seed=seed, subject=subject, process=me,
               epochs=len(state['history']), updates=state['updates'], selected_epoch=state['best_epoch'],
               selected_r=state['best_score'], selected_MSE=state['best_metrics']['MSE'],
               selected_prefix_updates=(state['best_epoch']+1)*grid.batches,
               training=state['training'], validation=state['validation'],
               selected_checkpoint_sha256=selected_sha, final_CURRENT_sha256=c.sha(folder / 'CURRENT.pt'),
               elapsed_seconds=time.monotonic()-WALL_START, CPU_seconds=time.process_time()-CPU_START,
               peak_CUDA_allocated=torch.cuda.max_memory_allocated(),
               peak_CUDA_reserved=torch.cuda.max_memory_reserved(),
               checkpoint_bytes={p.name:p.stat().st_size for p in (folder/'SELECTED.pt',folder/'CURRENT.pt')},
               protocol_sha256=state['protocol_sha256'], old_test_external_reads=0,
               original_complete_shared_FT_reused=True, Ccap_and_statistics_fixed=True)
    c.publish(folder / 'COMPLETED.json', end)
    print(dict(event='worker_timing', **end), flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--seed', type=int, required=True, choices=c.SEEDS)
    cli.add_argument('--subject', required=True)
    args = cli.parse_args()
    try:
        fit(args.seed, args.subject)
    except BaseException as exc:
        path = c.ROOT / f'workers/{args.seed}_{args.subject}_FAILURE.json'
        c.publish(path, dict(error=str(exc), traceback=traceback.format_exc(), process=c.identity(),
                            elapsed_seconds=time.monotonic()-WALL_START, automatic_retry=False))
        raise
