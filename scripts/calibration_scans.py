"""Resolved frozen-pulse calibration scans with the real waveform (level L2).

The one-axis scans of the earlier release used 25 equally spaced points on the design
mesh (L1).  At L1 the nominal 12-us pulse reaches 1e-7 at zero error, a value set by the
rotating-wave design model rather than by the physics, and the minimum was defined by a
single point.  Here every point is propagated with the adaptive real-waveform solver
(counter-rotating terms included), the offsets are dense near zero, and the minimum and
the curvature 1-F = F0 + c x^2 are reported, so that the scans are consistent with the
L2 values quoted elsewhere for the same pulses.

Usage: python scripts/calibration_scans.py [--workers 2]
Writes results/calibration_scans_L2.csv and results/calibration_scan_summary.json.
"""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1'); os.environ.setdefault('OMP_NUM_THREADS', '1')
import sys, json, time, argparse
from pathlib import Path
from dataclasses import replace
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / 'src'))
from qudit_control.io import load_pulse
from qudit_control import sensitivity as sens
from qudit_control.scenarios import projected_scenario, full_scenario
OUT = ROOT / 'results'

PULSES = ['nominal_N_B1.6_dual', 'nominal_nuclear_B1.6_single', 'robust_N_B1.6_single_seed1',
          'robust_N_B1.6_dual_refined', 'composable_N_B1.6_dual']
BASE = [0., .1, .2, .35, .5, .75, 1., 1.5, 2., 3., 4., 5., 6.]
# axis -> (unit label, scale that converts the grid value to model units, grid)
AXES = {
    'gain': ('percent', 1e-2, BASE),
    'A_z': ('kHz', 1e-3, BASE),
    'kappa': ('kHz', 1e-3, BASE),
    'B': ('mT', 1e-3, [0., .01, .02, .035, .05, .075, .1, .15, .2, .3, .5, .75, 1.]),
}
_cache = {}


def _pulse(name):
    if name not in _cache:
        _cache[name] = load_pulse(ROOT, name)[:2]
    return _cache[name]


def _eval(job):
    name, axis, value, level = job
    pr, x = _pulse(name)
    unit, scale, _ = AXES[axis]
    if axis == 'gain':
        kw = dict(gain=1 + scale * value)
    else:
        B, p = sens.perturbed(pr.B, pr.p, axis, scale * value)
        kw = dict(B=B, p=p)
    if level == 'L2':
        f, fs, _ = projected_scenario(pr, x, **kw)
    else:
        f, fs, _ = full_scenario(pr, x, dt=.00005, **kw)
    return dict(pulse=name, axis=axis, offset=value, unit=unit, level=level, fidelity=f, infidelity=1 - f, T_us=pr.T, tones=pr.J)


def symmetric(values):
    return sorted({-v for v in values} | set(values))


def summarise(df):
    out = {}
    coeff = sens.detuning_infidelity_coefficient()
    for (name, axis), g in df[df.level == 'L2'].groupby(['pulse', 'axis']):
        g = g.sort_values('offset')
        zero = float(g.loc[g.offset == 0, 'infidelity'].iloc[0])
        imin = g.infidelity.idxmin()
        near = g[np.abs(g.offset) <= sorted(np.abs(g.offset).unique())[4]]       # innermost points for the curvature
        c2, c1, c0 = np.polyfit(near.offset, near.infidelity, 2)
        def crossing(level):
            # first |offset| on either side where the infidelity exceeds the level (linear interpolation in log)
            res = []
            for side in (-1, 1):
                h = g[g.offset * side >= 0].assign(a=lambda z: np.abs(z.offset)).sort_values('a')
                x = h.a.values; y = h.infidelity.values
                idx = np.flatnonzero(y > level)
                if len(idx) == 0:
                    res.append(None)
                elif idx[0] == 0:
                    res.append(0.)
                else:
                    k = idx[0]
                    res.append(float(np.exp(np.interp(np.log(level), np.log(y[k - 1:k + 1]), np.log(np.maximum(x[k - 1:k + 1], 1e-12))))))
            return res
        T = float(g.T_us.iloc[0])
        entry = dict(unit=g.unit.iloc[0], T_us=T, infidelity_at_zero=zero, minimum_infidelity=float(g.infidelity.min()),
                     offset_of_minimum=float(g.offset.loc[imin]), curvature_per_unit2=float(c2), fitted_offset=float(c0),
                     tolerance_1e_3=crossing(1e-3), tolerance_1e_2=crossing(1e-2), n_points=int(len(g)))
        # comb detuning per unit of the axis (kHz) and the unprotected-rotation prediction for comparison
        if axis in ('A_z', 'B'):
            kHz_per_unit = 0.5 if axis == 'A_z' else 2.3987
            entry['comb_detuning_kHz_per_unit'] = kHz_per_unit
            entry['unprotected_curvature_prediction'] = coeff * (1e-3 * kHz_per_unit * T) ** 2
        out[f'{name}|{axis}'] = entry
    return out


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--workers', type=int, default=2); ap.add_argument('--pulses', default=','.join(PULSES)); args = ap.parse_args()
    t0 = time.time()
    names = args.pulses.split(',')
    jobs = [(n, a, v, 'L2') for n in names for a in AXES for v in symmetric(AXES[a][2])]
    # full-model confirmation of the minimum and of two off-centre points per axis for the nominal pulses
    jobs += [(n, a, v, 'L4') for n in names if n.startswith('nominal') for a in AXES for v in (-AXES[a][2][6], 0., AXES[a][2][6])]
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for k, r in enumerate(ex.map(_eval, jobs, chunksize=4)):
            rows.append(r)
            if k % 50 == 0:
                print('SCAN', k, len(jobs), r['pulse'], r['axis'], r['offset'], r['level'], f"{r['infidelity']:.3e}", round(time.time() - t0), 's', flush=True)
            if k % 100 == 99:
                pd.DataFrame(rows).to_csv(OUT / 'calibration_scans_L2.csv', index=False)
    df = pd.DataFrame(rows); df.to_csv(OUT / 'calibration_scans_L2.csv', index=False)
    summary = summarise(df)
    (OUT / 'calibration_scan_summary.json').write_text(json.dumps(summary, indent=2))
    for k, v in summary.items():
        print('SUMMARY', k, 'min %.3e at %.3g %s' % (v['minimum_infidelity'], v['offset_of_minimum'], v['unit']), 'tol(1e-3)', v['tolerance_1e_3'], 'tol(1e-2)', v['tolerance_1e_2'], flush=True)
    print('done', round(time.time() - t0), 's')
