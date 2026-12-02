"""Why this pulse configuration?  Number of tones, gate duration, single-tone alternative,
alternative drive operator and alternative nominal parameters.

(a) Number of tones.  The prepared-electron 12-us collective rotation is re-optimised with
    every subset of the seven carriers.  With a link missing the resonant coupling graph of
    the eight levels is disconnected; the block-diagonal bound
        F <= [d + (sum of nuclear norms of the diagonal blocks of G)^2] / d(d+1)
    is evaluated for comparison. It assumes omitted links are undriven; it is not
    a bound on the full real waveform, whose remaining tones also drive those links.
(b) Gate duration.  Nominal 7- and 14-tone pulses are optimised for durations from 1.5 to
    24 us with the per-tone bound scaled as a_max = 0.6/T (the same headroom over the
    rectangular amplitude 1/4T as at 12 us) and validated with the real waveform (L2).
(c) Single-tone alternative.  The collective rotation is decomposed into two-level
    rotations between adjacent levels, and the total duration at the same per-tone
    amplitude is computed.
(d) Hyperfine-modulation drive 2 S_z I_x (sign follows the electron state): the archived
    direct-drive pulses are evaluated with sign-adapted envelopes and re-optimised.
(e) Nominal gates recomputed at the central values of the published 47Ti fit.

Usage: python scripts/pulse_configuration_study.py [--parts a,b,c,d,e]
Writes results/tone_number_study.json, results/gate_duration_study.csv,
results/single_tone_decomposition.json, results/hyperfine_drive_study.json and
results/published_parameters_check.json (plus pulse files for parts a, b, d and e).
"""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1'); os.environ.setdefault('OMP_NUM_THREADS', '1')
import sys, json, time, argparse
from itertools import combinations
from pathlib import Path
from dataclasses import replace, asdict
import numpy as np
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / 'src'))
from qudit_control.io import load_pulse
from qudit_control.model import spin, target, fidelity, metrics
from qudit_control.extended import ExtendedProblem, nominal_parameters, integrate_extended, full_lab_midpoint, plain_envelope
from qudit_control.validation import resource_metrics
from qudit_control.decompose import block_bound, givens_decomposition
OUT = ROOT / 'results'; (OUT / 'pulses').mkdir(exist_ok=True)


def archive_control(name, pr, x, info, seed, maxiter, provenance):
    """Preserve a fitted waveform and sufficient metadata for independent propagation.

    Version 5.3.0 did not retain the tone-subset/duration arrays. New runs are archived
    under explicit names; an independent recalculation is never labelled an original.
    """
    cfg = dict(B=pr.B, T=pr.T, amax=pr.amax, ncoef=pr.ncoef, dt=pr.dt,
               active=list(pr.active), carrier_branches=list(pr.carrier_branches),
               mechanism=pr.mechanism, frame=pr.frame, parameters=asdict(pr.p),
               seed=int(seed), maxiter=int(maxiter))
    if pr.tones is not None:
        cfg['tones'] = list(pr.tones)
    if pr.carrier_offset is not None:
        cfg['carrier_offset'] = pr.carrier_offset.tolist()
    np.savez_compressed(OUT / 'pulses' / f'{name}.npz', x=np.asarray(x))
    rec = dict(info, config=cfg, status='completed', labels=pr.labels,
               archive_provenance=provenance)
    (OUT / f'{name}.json').write_text(json.dumps(rec, indent=2))
    return name


# ------------------------------------------------------------------ (a) number of tones
def tone_number(maxiter=500, seeds=(0, 1)):
    p = nominal_parameters(); G = target(p.I); rows = []
    full = ExtendedProblem(B=1.6, p=p, T=12., amax=.05, ncoef=14, dt=.0125, active=(0,))
    for J in range(7, 0, -1):
        for keep in combinations(range(7), J):
            missing = [k for k in range(7) if k not in keep]
            best = None
            for seed in (seeds if J < 7 else (0,)):
                pr = ExtendedProblem(B=1.6, p=p, T=12., amax=.05, ncoef=14, dt=.0125, active=(0,), tones=keep)
                opt, info = pr.optimize(maxiter=maxiter if J < 7 else 800, seed=seed)
                if best is None or info['worst_train'] > best[1]['worst_train']:
                    best = (opt.x, info, pr, seed)
            x, info, pr, seed = best
            l2, _ = integrate_extended(pr, x, max_step=.004)
            name = 'tones_N_B1.6_J%d_keep%s_T12' % (J, '_'.join(map(str, keep)))
            archive_control(name, pr, x, info, seed, maxiter if J < 7 else 800,
                            'Fresh tone-subset optimization from v5.3.1 or later; not a recovered v5.3.0 waveform.')
            rows.append(dict(n_tones=J, tones=list(keep), missing_links=missing, carriers_MHz=pr.freq.tolist(),
                             design_fidelity=info['worst_train'], L2_fidelity=l2['worst'], block_bound=block_bound(G, missing),
                             iterations=info['iterations'], pulse=name, selected_seed=int(seed)))
        sub = [r for r in rows if r['n_tones'] == J]
        b = max(sub, key=lambda r: r['L2_fidelity']); w = min(sub, key=lambda r: r['L2_fidelity'])
        print('TONES', J, 'subsets', len(sub), 'best L2 %.6f (bound %.6f, missing %s)' % (b['L2_fidelity'], b['block_bound'], b['missing_links']),
              'worst %.4f' % w['L2_fidelity'], flush=True)
    summary = []
    for J in range(1, 8):
        sub = [r for r in rows if r['n_tones'] == J]
        b = max(sub, key=lambda r: r['L2_fidelity'])
        summary.append(dict(n_tones=J, n_subsets=len(sub), best_L2_fidelity=b['L2_fidelity'], best_tones=b['tones'], best_block_bound=b['block_bound'],
                            worst_L2_fidelity=min(r['L2_fidelity'] for r in sub), median_L2_fidelity=float(np.median([r['L2_fidelity'] for r in sub])),
                            max_block_bound=max(r['block_bound'] for r in sub)))
    rec = dict(case='prepared electron, 1.6 T, 12 us, a_max 50 kHz, direct nuclear drive', all_carriers_MHz=full.freq.tolist(),
               comb_spacing_MHz=float(np.mean(np.abs(np.diff(full.freq)))), summary=summary, subsets=rows)
    (OUT / 'tone_number_study.json').write_text(json.dumps(rec, indent=2))
    return rec


# ------------------------------------------------------------------ (b) gate duration
def gate_duration(durations=(1.5, 2., 3., 4., 6., 8., 12., 16., 24.), maxiter=800):
    p = nominal_parameters(); rows = []
    for B, active, label in ((1.6, (0,), '7 tones, 1.6 T'), (1.6, (0, 1), '14 tones, 1.6 T'), (1.35, (0, 1), '14 tones, 1.35 T')):
        for T in durations:
            dt = min(.0125, T / 480); amax = .6 / T
            best = None
            for seed in (0, 1):
                pr = ExtendedProblem(B=B, p=p, T=T, amax=amax, ncoef=14, dt=dt, active=active)
                opt, info = pr.optimize(maxiter=maxiter, seed=seed)
                if best is None or info['worst_train'] > best[1]['worst_train']:
                    best = (opt.x, info, pr, seed)
            x, info, pr, seed = best
            l2, _ = integrate_extended(pr, x, max_step=min(.004, T / 3000))
            name = f'duration_N_B{B:g}_{"single" if len(active) == 1 else "dual"}_T{T:g}'
            archive_control(name, pr, x, info, seed, maxiter,
                            'Fresh duration optimization from v5.3.1 or later; not a recovered v5.3.0 waveform.')
            try:
                plain, _ = integrate_extended(pr, env=plain_envelope(pr), max_step=min(.004, T / 3000)); plain = plain['worst']
            except ValueError:
                plain = None
            res = resource_metrics(pr, x)
            inter, intra, _ = metrics(B, p)
            rows.append(dict(case=label, B_T=B, tones=pr.J, T_us=T, amax_kHz=1e3 * amax, dt_us=pr.dt, design_fidelity=info['worst_train'],
                             L2_fidelity=l2['worst'], L2_infidelity=1 - l2['worst'], unshaped_L2_fidelity=plain, peak_tone_kHz=1e3 * res['peak_tone_MHz'],
                             halfband_MHz=res['envelope_99pct_power_halfband_MHz'], inter_comb_MHz=inter, intra_comb_MHz=intra,
                             inverse_duration_MHz=1 / T, iterations=info['iterations'], pulse=name, selected_seed=int(seed)))
            print('DURATION', label, T, 'L2 infidelity %.3e' % (1 - l2['worst']), 'unshaped', None if plain is None else '%.3e' % (1 - plain), flush=True)
            pd.DataFrame(rows).to_csv(OUT / 'gate_duration_study.csv', index=False)
    return rows


# ------------------------------------------------------------------ (c) single-tone decomposition
def single_tone(amax=.05, T_multi=12.):
    p = nominal_parameters(); ix, _, _ = spin(p.I); G = target(p.I)
    steps, D = givens_decomposition(G)
    assert np.max(np.abs(D - np.diag(np.diag(D)))) < 1e-9
    rows = []; total_rect = 0.; total_same = 0.
    a_multi = .25 / T_multi                                       # per-tone amplitude of the unshaped multitone pulse
    for k, theta in steps:
        dm = abs(ix[k, k + 1])
        # resonant two-level rotation: angle theta = 2 pi * (2 a dm) * t  ->  t = theta / (4 pi a dm)
        t_rect = theta / (4 * np.pi * amax * dm); t_same = theta / (4 * np.pi * a_multi * dm)
        total_rect += t_rect; total_same += t_same
        rows.append(dict(link=int(k), angle_rad=theta, matrix_element=float(dm), duration_at_bound_us=float(t_rect), duration_at_multitone_amplitude_us=float(t_same)))
    rec = dict(target='exp(-i pi/2 I_y), I=7/2', n_two_level_rotations=len(steps), sum_of_angles_over_pi=float(sum(t for _, t in steps) / np.pi),
               per_tone_bound_kHz=1e3 * amax, total_duration_at_bound_us=total_rect, multitone_amplitude_kHz=1e3 * a_multi,
               total_duration_at_multitone_amplitude_us=total_same, multitone_duration_us=T_multi,
               ratio_at_equal_amplitude=total_same / T_multi,
               note='rectangular resonant pulses, no ramps, no selectivity margin and no diagonal corrections: a lower bound for a sequential single-tone implementation with adjacent rotations in this elimination order',
               steps=rows)
    (OUT / 'single_tone_decomposition.json').write_text(json.dumps(rec, indent=2))
    print('SINGLE-TONE', len(steps), 'rotations, total %.1f us at the bound, %.1f us at the multitone amplitude (multitone gate: %.0f us)' % (total_rect, total_same, T_multi), flush=True)
    return rec


# ------------------------------------------------------------------ (d) hyperfine-modulation drive
def hyperfine_drive(maxiter=800):
    rec = {}
    for name in ('nominal_nuclear_B1.6_single', 'nominal_N_B1.6_dual'):
        pr0, x0, meta = load_pulse(ROOT, name)
        kw = dict(B=pr0.B, p=pr0.p, T=pr0.T, amax=pr0.amax, ncoef=pr0.ncoef, dt=.0125, active=pr0.active)
        pr = ExtendedProblem(mechanism='hyperfine', **kw)
        # sign-adapted copy of the direct-drive pulse: the tones of the lower-state comb change sign
        c = np.asarray(x0).reshape(pr0.K, pr0.J, 2).copy(); nl = pr0.d - 1
        for k, s in enumerate(pr0.carrier_branches):
            if s == 0:
                c[:, k * nl:(k + 1) * nl, :] *= -1
        xa = c.ravel()
        adapted, _ = integrate_extended(pr, xa, max_step=.004)
        unadapted, _ = integrate_extended(pr, x0, max_step=.004)
        opt, info = pr.optimize(x0=xa, maxiter=maxiter)
        l2, _ = integrate_extended(pr, opt.x, max_step=.004)
        l4 = [full_lab_midpoint(pr, opt.x, dt=dt) for dt in (.0001, .00005)]
        l4a = full_lab_midpoint(pr, xa, dt=.00005)
        out = name.replace('nominal_nuclear', 'hyperfine').replace('nominal_N', 'hyperfine')
        cfg = dict(B=pr.B, T=pr.T, amax=pr.amax, ncoef=pr.ncoef, dt=pr.dt, active=list(pr.active), mechanism='hyperfine',
                   parameters=asdict(pr.p), seed=0, maxiter=maxiter)
        np.savez_compressed(OUT / 'pulses' / f'{out}.npz', x=opt.x)
        info.update(config=cfg, status='completed', labels=pr.labels, warm_start=f'{name} with sign-adapted lower-comb tones')
        (OUT / f'{out}.json').write_text(json.dumps(info, indent=2))
        rec[out] = dict(source=name, tones=pr.J, direct_pulse_unchanged_L2=unadapted['worst'], sign_adapted_L2=adapted['worst'], sign_adapted_L4=l4a['worst'],
                        reoptimised_L2=l2['worst'], reoptimised_L4=[dict(dt_us=z['dt_us'], fidelity=z['worst'], leakage=max(z['leakage'])) for z in l4],
                        iterations=info['iterations'])
        print('HYPERFINE', out, 'unchanged %.5f sign-adapted L2 %.6f L4 %.6f  re-optimised L2 %.7f L4 %.7f' % (
            unadapted['worst'], adapted['worst'], l4a['worst'], l2['worst'], l4[-1]['worst']), flush=True)
    (OUT / 'hyperfine_drive_study.json').write_text(json.dumps(rec, indent=2))
    return rec


# ------------------------------------------------------------------ (e) published central values
def published_parameters(maxiter=800):
    """Nominal gates at the central values of the published 47Ti fit (A_zz = 132.4 MHz, Q_zz = -2.9 MHz).

    kappa_47 = 2I(2I-1) Q_zz = 20 Q_zz for I = 5/2; kappa_49 = kappa_47 Q_49/Q_47 with the tabulated
    quadrupole moments 0.247 b and 0.302 b.
    """
    base = nominal_parameters()
    k47 = 20 * (-2.9); k49 = k47 * 0.247 / 0.302
    pub = replace(base, A_z=132.4, kappa=k49)
    rec = dict(nominal=dict(A_z=base.A_z, kappa49=base.kappa), published=dict(A_z=pub.A_z, Q_zz_47=-2.9, kappa47=k47, kappa49=k49), cases=[])
    for B in (1.35, 1.6):
        for label, pp in (('nominal', base), ('published', pub)):
            inter, intra, pur = metrics(B, pp)
            rec.setdefault('spectrum', []).append(dict(B_T=B, set=label, inter_comb_MHz=inter, comb_spacing_MHz=intra,
                                                       crossing_fields_T=[float(l * 3 * abs(pp.kappa) / (2 * pp.I * (2 * pp.I - 1)) / (2 * pp.gamma)) for l in (1, 2, 3)]))
    for active, lab in (((0,), '7 tones'), ((0, 1), '14 tones')):
        pr = ExtendedProblem(B=1.6, p=pub, T=12., amax=.05, ncoef=14, dt=.0125, active=active)
        opt, info = pr.optimize(maxiter=maxiter)
        l2, _ = integrate_extended(pr, opt.x, max_step=.004); l4 = full_lab_midpoint(pr, opt.x, dt=.00005)
        out = f'published_N_B1.6_{"single" if len(active) == 1 else "dual"}'
        cfg = dict(B=1.6, T=12., amax=.05, ncoef=14, dt=.0125, active=list(active), parameters=asdict(pub), seed=0, maxiter=maxiter)
        np.savez_compressed(OUT / 'pulses' / f'{out}.npz', x=opt.x)
        info.update(config=cfg, status='completed', labels=pr.labels)
        (OUT / f'{out}.json').write_text(json.dumps(info, indent=2))
        rec['cases'].append(dict(case=lab, pulse=out, L2_fidelity=l2['worst'], L4_fidelity=l4['worst'], leakage=max(l4['leakage']), carriers_MHz=pr.freq.tolist()))
        print('PUBLISHED', lab, 'L2 %.7f L4 %.7f' % (l2['worst'], l4['worst']), flush=True)
    (OUT / 'published_parameters_check.json').write_text(json.dumps(rec, indent=2))
    return rec


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--parts', default='a,b,c,d,e'); args = ap.parse_args()
    t0 = time.time(); parts = args.parts.split(',')
    if 'c' in parts: single_tone()
    if 'e' in parts: published_parameters()
    if 'd' in parts: hyperfine_drive()
    if 'a' in parts: tone_number()
    if 'b' in parts: gate_duration()
    print('done', round(time.time() - t0), 's')
