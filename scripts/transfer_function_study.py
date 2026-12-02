"""Sensitivity of the multitone gates to the amplitude and phase response of the RF line.

A line whose transfer function H(f) varies slowly over the 0.35-MHz bandwidth of one
envelope multiplies tone j by the complex gain c_j = H(f_j).  The script evaluates frozen
archived pulses (level L2) for
  (a) random static phase errors per tone,
  (b) random static amplitude errors per tone,
  (c) a pure delay (phase linear in frequency),
  (d) a linear amplitude tilt across the band.
For phase errors two fidelities are reported: against the nominal target, and against
the target in the frame implied by the tone phases, D G D^dagger, where D is the diagonal
unitary whose level phases are the cumulative tone phases.  The second number uses a branch-dependent reference. For a diagonal initial state, a
constant electron branch, the same phases throughout a complete sequence and population
readout, the diagonal conjugation is unobservable apart from off-resonant effects. It is
not a correction of an arbitrary target in a fixed external reference. This script
computes single-pulse statistics; phase_sequence_check.py supplies a separate example.

Usage: python scripts/transfer_function_study.py [--workers 2] [--samples 16]
Writes results/transfer_function_study.csv and results/transfer_function_summary.json.
"""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1'); os.environ.setdefault('OMP_NUM_THREADS', '1')
import sys, json, time, argparse
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / 'src'))
from qudit_control.io import load_pulse
from qudit_control.scenarios import projected_scenario, calibrated_frame_fidelity
OUT = ROOT / 'results'
PULSES = ['nominal_nuclear_B1.6_single', 'nominal_N_B1.6_dual', 'composable_N_B1.6_dual']
SEED = 20261201
_cache = {}


def _pulse(name):
    if name not in _cache:
        _cache[name] = load_pulse(ROOT, name)[:2]
    return _cache[name]


def _eval(job):
    name, kind, level, sample, amp, phase = job
    pr, x = _pulse(name)
    amp = np.asarray(amp); phase = np.asarray(phase)
    raw, _, U = projected_scenario(pr, x, tone_gain=amp * np.exp(1j * phase))
    cal, _ = calibrated_frame_fidelity(pr, U, phase)
    return dict(pulse=name, kind=kind, level=level, sample=sample, raw_infidelity=1 - raw, calibrated_frame_infidelity=1 - cal,
                tones=pr.J, f_min_MHz=float(pr.freq.min()), f_max_MHz=float(pr.freq.max()))


def build_jobs(samples):
    rng = np.random.default_rng(SEED); jobs = []
    for name in PULSES:
        pr, x = _pulse(name); J = pr.J; f = pr.freq
        jobs.append((name, 'nominal', 0., 0, np.ones(J).tolist(), np.zeros(J).tolist()))
        for sig in (1., 2., 5., 10., 20., 45.):                              # degrees rms per tone
            for k in range(samples):
                jobs.append((name, 'random_phase_deg', sig, k, np.ones(J).tolist(), (np.deg2rad(sig) * rng.standard_normal(J)).tolist()))
        for sig in (.5, 1., 2., 3., 5.):                                      # per cent rms per tone
            for k in range(samples):
                jobs.append((name, 'random_amplitude_percent', sig, k, (1 + 1e-2 * sig * rng.standard_normal(J)).tolist(), np.zeros(J).tolist()))
        for tau_ns in (1., 5., 20., 100., 1000.):                             # pure delay: phi_j = 2 pi f_j tau
            jobs.append((name, 'delay_ns', tau_ns, 0, np.ones(J).tolist(), (2 * np.pi * f * 1e-3 * tau_ns).tolist()))
        fc = .5 * (f.min() + f.max()); span = f.max() - f.min()
        for tilt in (-10., -5., -2., 2., 5., 10.):                            # amplitude tilt: +/- tilt/2 per cent at the band edges
            jobs.append((name, 'amplitude_tilt_percent', tilt, 0, (1 + 1e-2 * tilt * (f - fc) / span).tolist(), np.zeros(J).tolist()))
    return jobs


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--workers', type=int, default=2); ap.add_argument('--samples', type=int, default=16); args = ap.parse_args()
    t0 = time.time(); jobs = build_jobs(args.samples); rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for k, r in enumerate(ex.map(_eval, jobs, chunksize=4)):
            rows.append(r)
            if k % 60 == 0:
                print('TF', k, len(jobs), r['pulse'], r['kind'], r['level'], '%.3e %.3e' % (r['raw_infidelity'], r['calibrated_frame_infidelity']), round(time.time() - t0), 's', flush=True)
    df = pd.DataFrame(rows); df.to_csv(OUT / 'transfer_function_study.csv', index=False)
    summary = {}
    for (name, kind, level), g in df.groupby(['pulse', 'kind', 'level']):
        summary.setdefault(name, {}).setdefault(kind, []).append(dict(
            level=float(level), n=int(len(g)), raw_mean=float(g.raw_infidelity.mean()), raw_max=float(g.raw_infidelity.max()),
            calibrated_mean=float(g.calibrated_frame_infidelity.mean()), calibrated_max=float(g.calibrated_frame_infidelity.max())))
    for name in summary:
        nom = summary[name]['nominal'][0]['raw_mean']
        for kind in ('random_phase_deg', 'random_amplitude_percent'):
            rows_k = sorted(summary[name][kind], key=lambda z: z['level'])
            key = 'calibrated_mean' if kind == 'random_phase_deg' else 'raw_mean'
            # small-error coefficient: added infidelity per (rms)^2 from the two smallest levels
            summary[name][kind + '_coefficient_per_unit2'] = float(np.mean([(r[key] - nom) / r['level'] ** 2 for r in rows_k[:2]]))
    (OUT / 'transfer_function_summary.json').write_text(json.dumps(dict(seed=SEED, samples=args.samples, summary=summary), indent=2))
    for name in summary:
        for kind, vals in summary[name].items():
            if isinstance(vals, list):
                for v in sorted(vals, key=lambda z: z['level']):
                    print('SUMMARY', name, kind, v['level'], 'raw %.3e (max %.3e)  calibrated frame %.3e (max %.3e)' % (v['raw_mean'], v['raw_max'], v['calibrated_mean'], v['calibrated_max']), flush=True)
    print('done', round(time.time() - t0), 's')
