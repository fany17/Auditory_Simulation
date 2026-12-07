"""Independent full-record reference for D29 physical_batch; synthetic only."""
import math
import time

import numpy as np
import torch
from torch import nn

import pub_01_s03_ss07_personal_transformer_core as c


class SyntheticSignals:
    def __init__(self):
        rng = np.random.default_rng(112329)
        self.values = {}
        for i, length in enumerate((1033, 1177)):
            x = rng.normal(size=(length, 64)) + i * .7
            y = .2 * x[:, 0] + np.sin(np.arange(length) * .017) + i * .31
            self.values[f'fake_record_{i}'] = (torch.tensor(x), torch.tensor(y))

    def get(self, row):
        return self.values[row['record']]


class AnalyticDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.a = nn.Parameter(torch.tensor(.37, dtype=torch.float64))
        self.b = nn.Parameter(torch.tensor(-.19, dtype=torch.float64))

    def forward(self, x, starts):
        return self.a * x[:, :, 0] + self.b * x[:, :, 1].mean(1, keepdim=True)


def whole_record_reference(signals, rows):
    reference = {}
    spans = []
    # This reference enumerates every native window over each entire record.
    # It never uses the production span/neighbour-index implementation.
    for row in rows:
        x, y = (t.numpy() for t in signals.get(row))
        length = len(x)
        weight = np.zeros(length)
        derivative_a = np.zeros(length)
        derivative_b = np.zeros(length)
        for start in range(0, length - 192 + 1, 96):
            hann = np.hanning(192)
            derivative_a[start:start+192] += hann * x[start:start+192, 0]
            derivative_b[start:start+192] += hann * x[start:start+192, 1].mean()
            weight[start:start+192] += hann
        mask = weight > 1e-8
        derivative_a[mask] /= weight[mask]
        derivative_b[mask] /= weight[mask]
        prediction = .37 * derivative_a - .19 * derivative_b
        reference[row['record']] = (prediction, mask, derivative_a, derivative_b, y)
        for start in range(0, length - 512 + 1, 6):
            spans.append((row['record'], start))
    return reference, spans


def analytic_loss_gradient(pred, target, mask, da, db):
    error = np.zeros_like(pred)
    total = int(mask.sum())
    pcc = []
    for i, valid in enumerate(mask):
        p, y = pred[i, valid], target[i, valid]
        pc, yc = p-p.mean(), y-y.mean()
        p2, y2 = pc @ pc, yc @ yc
        raw_denom = math.sqrt(p2*y2)
        denom = max(raw_denom, 1e-5)
        r = float(pc @ yc / denom)
        pcc.append(r)
        derivative_r = yc/denom
        if raw_denom > 1e-5:
            derivative_r -= r * pc/p2
        error[i, valid] = .8 * 2 * (p-y)/total - .2/len(pred) * derivative_r
    mse = float(np.sum((pred-target)[mask]**2)/total)
    return .8*mse-.2*np.mean(pcc), np.array([np.sum(error*da), np.sum(error*db)])


def main():
    started = time.monotonic()
    torch.set_num_threads(1)
    signals = SyntheticSignals()
    rows = [dict(record=f'fake_record_{i}', common_samples=n) for i, n in enumerate((1033, 1177))]
    reference, all_spans = whole_record_reference(signals, rows)
    cases = []
    for batch in (8, 64):
        grid = c.Grid(rows, signals, batch=batch)
        c.need(grid.windows == len(all_spans) == 198, 'Independent synthetic 512-grid count')
        crossing = next(i for i in range(grid.batches)
                        if len({record for record, _ in all_spans[i*batch:(i+1)*batch]}) > 1)
        for step in sorted({0, crossing, grid.batches-1}):
            model = AnalyticDecoder()
            pred, target, mask, cost = c.physical_batch(model, grid, step)
            selected = all_spans[step*batch:(step+1)*batch]
            arrays = [[] for _ in range(5)]
            for record, start in selected:
                p, m, da, db, y = reference[record]
                for dest, value in zip(arrays, (p, m, da, db, y)):
                    dest.append(value[start:start+512])
            rp, rm, ra, rb, ry = map(np.stack, arrays)
            c.need(np.array_equal(mask.numpy(), rm), 'Independent full-record valid mask, including end tails')
            c.need(np.array_equal(target.numpy(), ry), 'Independent record-local target slices')
            wave_error = float(abs(pred.detach().numpy()[rm]-rp[rm]).max())
            loss = c.mixed_loss(pred, target, mask)
            reference_loss, reference_gradient = analytic_loss_gradient(rp, ry, rm, ra, rb)
            loss.backward()
            observed_gradient = np.array([float(model.a.grad), float(model.b.grad)])
            grad_error = float(abs(observed_gradient-reference_gradient).max())
            loss_error = abs(float(loss.detach())-reference_loss)
            c.need(wave_error <= 1e-10 and grad_error <= 1e-10 and loss_error <= 1e-10,
                   'Physical-batch output/loss/analytic parameter-gradient bridge')
            cases.append(dict(batch=batch, step=step, record_count=len({r for r, _ in selected}),
                              physical_spans=len(selected), undefined_target_points=int((~rm).sum()),
                              maximum_output_error=wave_error, maximum_analytic_parameter_gradient_error=grad_error,
                              loss_error=loss_error, cost=cost))
    c.need(any(r['record_count'] == 2 for r in cases) and any(r['undefined_target_points'] > 0 for r in cases),
           'Actual crossing and masked-tail cases exercised')
    p = c.ROOT / 'engineering/PHYSICAL_BATCH_INDEPENDENT_CHECK.json'
    c.publish(p, dict(passed=True, scope='Two synthetic records; independent complete native-grid Hann reference',
                     sources={str(__file__):c.sha(__file__), str(c.__file__):c.sha(c.__file__)},
                     cases=cases, actual_signal_or_weight_reads=0, actual_NN_windows=0,
                     optimizer_updates=0, CPU_threads=1, wall_seconds=time.monotonic()-started))
    print(c.read(p), flush=True)


if __name__ == '__main__':
    main()
