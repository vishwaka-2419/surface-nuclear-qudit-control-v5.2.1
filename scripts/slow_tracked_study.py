"""Electron-mediated gate at a lower illustrative drive strength.

The 12-us electron-mediated gates of the main study need an electron Rabi amplitude of
tens of MHz per tone, with a substantially larger total transverse coefficient.  This script repeats the design for a longer gate (default
60 us), for which the largest optimized per-tone electron Rabi amplitude is about 14.5 MHz, and compares
  (i)   a pulse designed with the linearly projected operator (no drive-induced shift),
  (ii)  the same pulse with only the carriers moved by the predicted shift, and
  (iii) the shift-tracked second-order design,
each validated in the second-order model (L3) and in the complete 16-level model (L4).
The raw envelope bound at 60 us is .01 MHz, giving a 97.44-MHz electron-tone
Rabi bound; the actual waveform uses 43 MHz RMS and 177 MHz peak of b_e(t).
These are not a demonstrated multitone waveform at the nuclear frequencies.
Legacy rms_electron_rabi_MHz result keys denote RMS b_e(t).
The accumulated comb phase Delta_f*T scales as 1/T, so the untracked error decreases with
the gate duration but does not disappear.

Usage: python scripts/slow_tracked_study.py [--T 60] [--mechanism electron]
Writes results/slow_gate_study_<mechanism>_T<T>.json and the records of the two pulses
(slow_linear_<mechanism>_T<T>, slow_tracked_<mechanism>_T<T>).
"""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1'); os.environ.setdefault('OMP_NUM_THREADS', '1')
import sys, json, time, gc, argparse
from pathlib import Path
from dataclasses import asdict
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / 'src')); sys.path.insert(0, str(ROOT / 'scripts'))
from qudit_control.extended import ExtendedProblem, nominal_parameters, integrate_extended, full_lab_midpoint, plain_envelope
from qudit_control.stark_control import StarkProblem
from qudit_control.virtual_electron import integrate_second_order
from qudit_control.validation import resource_metrics, envelope_function
from qudit_control.model import MU_B
from qudit_control.requirements import electron_splitting
from stark_tracking_study import mean_u2, predicted_offsets
OUT = ROOT / 'results'; (OUT / 'pulses').mkdir(exist_ok=True)


def save(name, pr, x, info, extra):
    cfg = dict(B=pr.B, T=pr.T, amax=pr.amax, ncoef=pr.ncoef, dt=pr.dt, active=list(pr.active), mechanism=pr.mechanism,
               parameters=asdict(pr.p), seed=0)
    if pr.carrier_offset is not None:
        cfg['carrier_offset'] = pr.carrier_offset.tolist()
    rec = dict(config=cfg, status='completed'); rec.update(extra)
    rec.update({k: v for k, v in info.items() if k != 'history'})
    np.savez_compressed(OUT / 'pulses' / f'{name}.npz', x=x)
    (OUT / f'{name}.json').write_text(json.dumps(rec, indent=2))


def validate(pr, x, steps):
    l3 = integrate_second_order(pr, x)
    l4 = [full_lab_midpoint(pr, x, dt=dt) for dt in steps]
    return dict(L3=l3['worst'], mean_u_squared_MHz2=l3['mean_u_squared_MHz2'], adjacent_shift_kHz=1e3 * l3['maximum_adjacent_mean_shift_MHz'],
                L4=[dict(dt_us=z['dt_us'], fidelity=z['worst'], leakage=max(z['leakage'])) for z in l4])


def run(T=60., mechanism='electron', budget=(300, 200), rounds=2, steps=(.0001, .00005, .000025)):
    p = nominal_parameters(); B = 1.6; t0 = time.time()
    amax = .05 * 12. / T                                   # the same headroom as the 12-us designs
    kw = dict(B=B, p=p, T=T, amax=amax, ncoef=14, active=(0,), mechanism=mechanism)
    tag = f'{mechanism}_T{T:g}'
    omega_per_u = MU_B * p.g_t / p.gamma; nu_e = electron_splitting(B, p)
    rec = dict(T_us=T, mechanism=mechanism, amax_MHz=amax, electron_rabi_per_unit_u=omega_per_u, electron_splitting_MHz=nu_e)
    # (i) linearly projected design
    lin = ExtendedProblem(dt=.0125, **kw)
    opt, info = lin.optimize(maxiter=800)
    xl = opt.x
    l2, _ = integrate_extended(lin, xl, max_step=.004)
    res = resource_metrics(lin, xl)
    v = validate(lin, xl, steps[:2])
    rec['linear_design'] = dict(L2_own_model=l2['worst'], **v, peak_tone_nuclear_equivalent_kHz=1e3 * res['peak_tone_MHz'],
                                peak_tone_electron_rabi_MHz=res['peak_tone_MHz'] * omega_per_u,
                                rms_electron_rabi_MHz=float(np.sqrt(v['mean_u_squared_MHz2']) * omega_per_u))
    save(f'slow_linear_{tag}', lin, xl, info, dict(design_model='linear projected'))
    print('LINEAR', tag, 'own model %.7f  L3 %.5f  L4 %.5f  shift %.3f kHz  phase/level %.2f deg  rms b_e %.1f MHz' % (
        l2['worst'], v['L3'], v['L4'][-1]['fidelity'], v['adjacent_shift_kHz'], 360 * 1e-3 * v['adjacent_shift_kHz'] * T, rec['linear_design']['rms_electron_rabi_MHz']), round(time.time() - t0), 's', flush=True)
    # (ii) carriers moved by the predicted shift, envelopes of the linear design unchanged
    u2 = mean_u2(lin, xl); off = predicted_offsets(lin, u2)
    moved = ExtendedProblem(dt=.0125, carrier_offset=off, **kw)
    v = validate(moved, xl, steps[:2])
    rec['carriers_moved_only'] = dict(carrier_offset_kHz=(1e3 * off).tolist(), **v)
    print('MOVED', tag, 'offsets kHz', np.round(1e3 * off, 3), 'L3 %.6f  L4 %.6f' % (v['L3'], v['L4'][-1]['fidelity']), round(time.time() - t0), 's', flush=True)
    # (iii) shift-tracked second-order design (same procedure as scripts/stark_tracking_study.py)
    u2 = mean_u2(lin, env=plain_envelope(lin)); off = predicted_offsets(lin, u2); x = None; log = [dict(stage='plain_prediction', mean_u2_MHz2=u2, offsets_kHz=(1e3 * off).tolist())]
    for r in range(rounds):
        for dt, iters in zip((.025, .0125), budget):
            sp = StarkProblem(dt=dt, carrier_offset=off, **kw)
            op, inf = sp.optimize(x0=sp.initial(seed=0) if x is None else x, maxiter=iters); x = op.x
            print('STAGE', tag, 'round', r, 'dt', dt, 'worst_train %.7f' % inf['worst_train'], 'iters', inf['iterations'], round(time.time() - t0), 's', flush=True)
            del sp; gc.collect()
        used = off.copy()
        pr = ExtendedProblem(dt=.0125, carrier_offset=used, **kw)
        u2 = mean_u2(pr, x); new = predicted_offsets(pr, u2)
        log.append(dict(stage=f'round{r}', mean_u2_MHz2=u2, offsets_kHz=(1e3 * used).tolist(), updated_offsets_kHz=(1e3 * new).tolist()))
        if r < rounds - 1:
            off = new
    pr = ExtendedProblem(dt=.0125, carrier_offset=used, **kw)
    v = validate(pr, x, steps)
    res = resource_metrics(pr, x)
    rec['tracked_design'] = dict(carrier_offset_kHz=(1e3 * used).tolist(), log=log, **v,
                                 peak_tone_electron_rabi_MHz=res['peak_tone_MHz'] * omega_per_u,
                                 rms_electron_rabi_MHz=float(np.sqrt(v['mean_u_squared_MHz2']) * omega_per_u),
                                 accumulated_phase_deg_per_level=360 * 1e-3 * v['adjacent_shift_kHz'] * T)
    save(f'slow_tracked_{tag}', pr, x, dict(iterations=sum(budget) * rounds), dict(design_model='second_order_electron_tracked', log=log))
    print('TRACKED', tag, 'L3 %.7f' % v['L3'], 'L4', ['%.7f' % z['fidelity'] for z in v['L4']], 'shift %.3f kHz' % v['adjacent_shift_kHz'], round(time.time() - t0), 's', flush=True)
    rec['elapsed_s'] = time.time() - t0
    (OUT / f'slow_gate_study_{tag}.json').write_text(json.dumps(rec, indent=2))     # not slow_tracked_<tag>.json: that is the pulse record
    return rec


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--T', type=float, default=60.); ap.add_argument('--mechanism', default='electron'); args = ap.parse_args()
    run(args.T, args.mechanism)
