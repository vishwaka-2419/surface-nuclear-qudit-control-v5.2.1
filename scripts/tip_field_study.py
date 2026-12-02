"""Tip-field sensitivity of the nuclear transition frequencies and of frozen pulses.

The tip field of the nominal parameter set (67.9 mT at 5 degrees from the external
field) acts on the electron only.  Its transverse component tilts the electron
quantization axis and thereby changes the hyperfine field seen by the nucleus.  This
script (i) computes the exact 16-level sensitivities of the fourteen transition
frequencies and compares them with the leading-order tilt formula, (ii) follows the
sensitivity as a function of the tip-field angle and of a dipolar (nuclear-acting)
fraction of the tip field, (iii) propagates frozen archived pulses for a displaced
tip-field magnitude and angle (L2, with L4 spot checks), (iv) averages the infidelity
over quasi-static Gaussian tip-field noise, and (v) repeats the scan for pulses
re-optimised at other tip-field angles to test the sin^2(phi) scaling.

Usage: python scripts/tip_field_study.py [--workers 2] [--quick]
Writes results/tip_field_sensitivity.json, results/tip_field_scans.csv,
results/tip_field_noise.csv and results/tip_field_angle_check.csv.
"""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1'); os.environ.setdefault('OMP_NUM_THREADS', '1')
import sys, json, time, argparse
from pathlib import Path
from dataclasses import replace, asdict
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / 'src'))
from qudit_control.io import load_pulse
from qudit_control.extended import ExtendedProblem, nominal_parameters
from qudit_control import sensitivity as sens
from qudit_control.scenarios import projected_scenario, full_scenario
OUT = ROOT / 'results'

PULSES = ['nominal_nuclear_B1.6_single', 'nominal_N_B1.6_dual', 'composable_N_B1.6_dual',
          'robust_N_B1.6_single_seed1', 'robust_N_B1.6_dual_refined']
DBT_MT = [0., .25, .5, 1., 1.5, 2., 3., 4., 6., 8., 10., 15., 20.]
DPHI_DEG = [0., .05, .1, .2, .3, .5, .75, 1., 1.5, 2.]
_cache = {}


def _pulse(name):
    if name not in _cache:
        _cache[name] = load_pulse(ROOT, name)[:2]
    return _cache[name]


def _eval(job):
    name, axis, value, level = job
    pr, x = _pulse(name)
    B, p = sens.perturbed(pr.B, pr.p, axis, value)
    if level == 'L2':
        f, fs, _ = projected_scenario(pr, x, B=B, p=p)
    else:
        f, fs, _ = full_scenario(pr, x, B=B, p=p, dt=.00005)
    return dict(pulse=name, axis=axis, offset=value, level=level, fidelity=f, branch_fidelities=json.dumps(fs))


def symmetric(values):
    return sorted({-v for v in values} | set(values))


def sensitivity_record(B=1.6):
    p = nominal_parameters()
    rec = dict(B_T=B, parameters=asdict(p), analytic=sens.analytic_tip_sensitivity(B, p),
               coefficients=sens.comb_detuning_coefficients(B, p),
               detuning_infidelity_coefficient=sens.detuning_infidelity_coefficient(p.I))
    # exact shift of the combs when the tip field is removed, and when it is aligned with the external field
    rec['shift_tip_removed_MHz'] = (sens.transition_frequencies(B, replace(p, B_tip=0.)) - sens.transition_frequencies(B, p)).tolist()
    rec['shift_tip_aligned_MHz'] = (sens.transition_frequencies(B, replace(p, tip_angle=0.)) - sens.transition_frequencies(B, p)).tolist()
    # angle dependence at fixed tip-field magnitude
    rows = []
    for phi in (0., 1., 2., 3., 5., 8., 10., 12., 15., 20., 25., 30., 40., 50., 60., 70., 80., 90.):
        q = replace(p, tip_angle=phi)
        a = sens.analytic_tip_sensitivity(B, q)
        e = sens.frequency_sensitivity(B, q, 'B_tip')
        ea = sens.frequency_sensitivity(B, q, 'tip_angle')
        rows.append(dict(tip_angle_deg=phi, tilt_deg=a['tilt_deg'], static_shift_kHz=1e3 * a['static_comb_shift_MHz'],
                         exact_static_shift_kHz=float(1e3 * np.mean(sens.transition_frequencies(B, q) - sens.transition_frequencies(B, replace(q, B_tip=0.)))),
                         dnu_dBtip_kHz_per_mT_analytic=a['dnu_dBtip_MHz_per_T'], dnu_dBtip_kHz_per_mT_exact_mean=float(e.mean()),
                         dnu_dBtip_kHz_per_mT_exact_min=float(e.min()), dnu_dBtip_kHz_per_mT_exact_max=float(e.max()),
                         dnu_dangle_kHz_per_deg_analytic=1e3 * a['dnu_dangle_MHz_per_deg'], dnu_dangle_kHz_per_deg_exact_mean=float(1e3 * ea.mean())))
    rec['angle_dependence'] = rows
    # tip-field magnitude dependence at the nominal angle (static comb shift)
    rows = []
    for bt in (0., .01, .02, .04, .0679, .1, .15, .2, .3):
        q = replace(p, B_tip=bt)
        rows.append(dict(B_tip_mT=1e3 * bt, tilt_deg=sens.analytic_tip_sensitivity(B, q)['tilt_deg'],
                         static_shift_kHz_analytic=1e3 * sens.comb_shift_from_tilt(B, q),
                         static_shift_kHz_exact=float(1e3 * np.mean(sens.transition_frequencies(B, q) - sens.transition_frequencies(B, replace(q, B_tip=0.))))))
    rec['magnitude_dependence'] = rows
    # a dipolar fraction of the tip field also acts on the nucleus (external-field-like sensitivity)
    rows = []
    for eta in (0., .1, .25, .5, 1.):
        q = replace(p, tip_nuclear=eta)
        e = sens.frequency_sensitivity(B, q, 'B_tip')
        rows.append(dict(tip_nuclear_fraction=eta, lower_mean_kHz_per_mT=float(e[0].mean()), upper_mean_kHz_per_mT=float(e[1].mean())))
    rec['dipolar_fraction'] = rows
    # external-field misalignment is equivalent to a transverse field on the electron: tilt = (g_t/g_z) alpha
    rec['field_misalignment'] = dict(tilt_per_misalignment=p.g_t / p.g_z,
                                     note='an external field tilted by alpha from the surface normal tilts the electron axis by (g_t/g_z) alpha; static, absorbed by local calibration')
    return rec


def noise_average(name, sigmas_mT, nodes=11):
    """Quasi-static Gaussian tip-field noise: Gauss-Hermite average of the L2 infidelity."""
    pr, x = _pulse(name)
    xs, ws = np.polynomial.hermite_e.hermegauss(nodes)
    ws = ws / ws.sum()
    rows = []
    for s in sigmas_mT:
        vals = [1 - projected_scenario(pr, x, p=replace(pr.p, B_tip=pr.p.B_tip + 1e-3 * s * u))[0] for u in xs]
        rows.append(dict(pulse=name, sigma_mT=s, mean_infidelity=float(np.dot(ws, vals)), nominal_infidelity=float(vals[nodes // 2]),
                         max_node_infidelity=float(max(vals)), nodes=nodes))
    return rows


def angle_check(phi, maxiter=600):
    """Re-optimise the prepared-electron 12-us pulse at tip angle phi and scan the tip-field magnitude (L2)."""
    p = replace(nominal_parameters(), tip_angle=phi)
    pr = ExtendedProblem(B=1.6, p=p, T=12., amax=.05, ncoef=14, dt=.0125, active=(0,))
    opt, info = pr.optimize(maxiter=maxiter)
    x = opt.x
    slope = float(sens.frequency_sensitivity(1.6, p, 'B_tip').mean())      # MHz/T = kHz/mT
    rows = []
    for d in symmetric([0., .5, 1., 2., 4.]):
        f, _, _ = projected_scenario(pr, x, p=replace(p, B_tip=p.B_tip + 1e-3 * d))
        rows.append(dict(tip_angle_deg=phi, delta_Btip_mT=d, infidelity=1 - f, comb_detuning_kHz=slope * d,
                         predicted_infidelity=sens.detuning_infidelity_coefficient() * (1e-3 * slope * d * pr.T) ** 2,
                         dnu_dBtip_kHz_per_mT=slope))
    return rows


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--workers', type=int, default=2); ap.add_argument('--quick', action='store_true'); args = ap.parse_args()
    t0 = time.time()
    rec = sensitivity_record()
    (OUT / 'tip_field_sensitivity.json').write_text(json.dumps(rec, indent=2))
    a = rec['analytic']
    print('SENS tilt %.4f deg  static %.3f kHz  dnu/dBt %.4f kHz/mT  dnu/dphi %.3f kHz/deg  dnu/dBx %.3f kHz/mT' % (
        a['tilt_deg'], 1e3 * a['static_comb_shift_MHz'], a['dnu_dBtip_MHz_per_T'], 1e3 * a['dnu_dangle_MHz_per_deg'], a['dnu_dBtransverse_MHz_per_T']), flush=True)
    pulses = PULSES[:2] if args.quick else PULSES
    jobs = [(n, 'B_tip', 1e-3 * v, 'L2') for n in pulses for v in symmetric(DBT_MT)]
    jobs += [(n, 'tip_angle', v, 'L2') for n in pulses for v in symmetric(DPHI_DEG)]
    # L4 spot checks of the direct-drive pulses and the full L4 scan of the shift-tracked electron-mediated pulse
    jobs += [(n, 'B_tip', 1e-3 * v, 'L4') for n in ('nominal_nuclear_B1.6_single', 'nominal_N_B1.6_dual') for v in (-5., 0., 5.)]
    jobs += [(n, 'tip_angle', v, 'L4') for n in ('nominal_nuclear_B1.6_single',) for v in (-1., 1.)]
    if not args.quick:
        jobs += [('tracked_electron_B1.6_single', 'B_tip', 1e-3 * v, 'L4') for v in symmetric([0., 1., 2., 5., 10.])]
        jobs += [('tracked_electron_B1.6_single', 'tip_angle', v, 'L4') for v in symmetric([0., .2, .5, 1.])]
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for k, r in enumerate(ex.map(_eval, jobs, chunksize=4)):
            rows.append(r)
            if k % 40 == 0:
                print('SCAN', k, len(jobs), r['pulse'], r['axis'], r['offset'], r['level'], f"{1 - r['fidelity']:.3e}", round(time.time() - t0), 's', flush=True)
    df = pd.DataFrame(rows); df['infidelity'] = 1 - df.fidelity
    df.to_csv(OUT / 'tip_field_scans.csv', index=False)
    noise = []
    for n in (pulses if args.quick else ['nominal_nuclear_B1.6_single', 'nominal_N_B1.6_dual', 'robust_N_B1.6_dual_refined']):
        noise += noise_average(n, [1., 2., 5.]); print('NOISE', noise[-3:], flush=True)
    pd.DataFrame(noise).to_csv(OUT / 'tip_field_noise.csv', index=False)
    chk = []
    for phi in ((10., 20.) if args.quick else (0., 10., 20., 40.)):
        chk += angle_check(phi); print('ANGLE', phi, 'done', round(time.time() - t0), 's', flush=True)
    pd.DataFrame(chk).to_csv(OUT / 'tip_field_angle_check.csv', index=False)
    print('done', round(time.time() - t0), 's')
