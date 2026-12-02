"""Effects that are not part of the coherent model: tunnelling/substrate-electron scattering,
nuclear population relaxation, and the bound that electron switching puts on nuclear coherence.

(a) Probability that an electron-state change also changes the nuclear label m, from the
    exact 16 eigenstates and to leading order in A_t/2 nu_e.
(b) Korringa-type rate model normalised to an electron lifetime: nuclear lifetime of every
    label m at zero bias, and the nuclear-flip probability accumulated during one gate.
(c) What the measured nuclear lifetime implies for the electron jump rate if hyperfine-mediated
    transitions were the only relaxation channel (an upper bound on that rate).
(d) Illustrative driven 12-us gate under a chosen symmetric adjacent-level relaxation channel,
    normalised to a lifetime of the m = -7/2 level (measured: 5.3 s pulsed, about 0.1-0.3 s
    under continuous readout).
(e) Jump-free timescale tau_c/p_e in the slow-switching regime, compared with the exact
    idle telegraph channel. It is not a general upper bound on T2, in particular in the
    fast-switching/motional-narrowing limit. A measured edge-state lifetime alone does
    not bound the complete qudit relaxation generator.

Usage: python scripts/relaxation_study.py
Writes results/relaxation_study.json and results/relaxation_channel.csv.
"""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1'); os.environ.setdefault('OMP_NUM_THREADS', '1')
import sys, json
from pathlib import Path
import numpy as np
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / 'src'))
from qudit_control.io import load_pulse
from qudit_control.extended import nominal_parameters
from qudit_control import relaxation as rel
from qudit_control.requirements import electron_splitting, thermal_population, no_jump_probability
from qudit_control.noise import idle_telegraph_exact
OUT = ROOT / 'results'
B = 1.6; TEMP = 0.4; T_GATE = 12.          # T, K, us
T1_PULSED_US = 5.3e6                        # measured nuclear lifetime of m = -7/2 with zero bias between probes
T1_CW_US = (1e5, 3e5)                       # measured dwell times under continuous readout (on/off resonance)


def main():
    p = nominal_parameters(); nu = electron_splitting(B, p); pe = thermal_population(B, p, TEMP)
    m = np.arange(p.I, -p.I - 1, -1.)
    flip, intra = rel.jump_flip_probability(B, p)
    lead = rel.leading_order_flip_probability(B, p)
    flip_xy, _ = rel.jump_flip_probability(B, p, components=('x', 'y'))
    rec = dict(B_T=B, temperature_K=TEMP, electron_splitting_MHz=nu, admixture_At_over_2nu=p.A_t / (2 * nu),
               thermal_excited_fraction=pe, m=m.tolist(),
               jump_flip_probability=dict(lower=flip[0].tolist(), upper=flip[1].tolist(), mean=float(flip.mean()), max=float(flip.max()),
                                          transverse_only_max=float(flip_xy.max()),
                                          leading_order_lower=lead[0].tolist(), leading_order_upper=lead[1].tolist(),
                                          intra_branch_relative_weight_max=float(intra.max())))
    # (b) Korringa model for several electron lifetimes
    rows = []
    for T1e in (0.1, 0.3, 1.0, 10.):
        life = rel.nuclear_lifetimes(B, p, TEMP, T1e)
        jumps_per_gate = life['electron_jump_rate_per_us'] * T_GATE
        rows.append(dict(electron_T1_us=T1e, electron_jump_rate_per_us=life['electron_jump_rate_per_us'], jumps_per_gate=jumps_per_gate,
                         nuclear_lifetime_edge_ms=1e-3 * float(life['lifetime_thermal_us'][-1]), nuclear_lifetime_centre_ms=1e-3 * float(life['lifetime_thermal_us'][3]),
                         nuclear_lifetime_min_ms=1e-3 * float(life['lifetime_thermal_us'].min()),
                         nuclear_flip_probability_per_gate_max=float((life['rate_thermal'] * T_GATE).max()),
                         nuclear_flip_probability_per_gate_edge=float(life['rate_thermal'][-1] * T_GATE)))
    rec['korringa_model'] = rows
    # (c) electron jump rate implied by the measured nuclear lifetime (edge level, lower electron state dominant)
    life = rel.nuclear_lifetimes(B, p, TEMP, 0.1)
    scale = life['lifetime_thermal_us'][-1] / T1_PULSED_US              # model rate is too fast by this factor
    rec['implied_by_measured_lifetime'] = dict(
        measured_nuclear_lifetime_s=T1_PULSED_US * 1e-6, model_lifetime_ms_for_100ns=1e-3 * float(life['lifetime_thermal_us'][-1]),
        model_over_measured_rate=float(1 / scale), max_electron_jump_rate_per_us=float(life['electron_jump_rate_per_us'] * scale),
        equivalent_tau_c_us=float(0.1 / scale), max_jumps_per_gate=float(life['electron_jump_rate_per_us'] * scale * T_GATE),
        nuclear_flip_probability_per_gate_measured=T_GATE / T1_PULSED_US,
        nuclear_flip_probability_per_gate_cw_readout=[T_GATE / t for t in T1_CW_US],
        note='upper bound on the zero-bias electron jump rate if hyperfine-mediated transitions were the only nuclear relaxation channel; '
             'the published rate model does not reproduce the measured lifetime either, so this value is not used as an input')
    # (d) driven gate with population relaxation
    pr, x, _ = load_pulse(ROOT, 'nominal_nuclear_B1.6_single')
    base = rel.relaxation_channel(pr, x, np.zeros((pr.d, pr.d)))['fidelity']
    chan = []
    for life_us in (5.3e6, 3e5, 1e5, 1e4, 1e3, 1e2):
        r = rel.relaxation_channel(pr, x, rel.ladder_rates(p.I, life_us))
        chan.append(dict(edge_lifetime_us=life_us, fidelity=r['fidelity'], added_infidelity=base - r['fidelity'], mean_out_rate_per_us=r['mean_out_rate_per_us'],
                         trace_preservation=r['trace_preservation'], coefficient=(base - r['fidelity']) / (r['mean_out_rate_per_us'] * pr.T)))
    pd.DataFrame(chan).to_csv(OUT / 'relaxation_channel.csv', index=False)
    # lifetime of the edge level for which relaxation alone costs 1e-3 (log-log interpolation of the scan)
    added = np.array([c['added_infidelity'] for c in chan]); lifes = np.array([c['edge_lifetime_us'] for c in chan])
    order = np.argsort(added)
    need = float(np.exp(np.interp(np.log(1e-3), np.log(added[order]), np.log(lifes[order]))))
    rec['relaxation_channel'] = dict(pulse='nominal_nuclear_B1.6_single', unitary_L1_fidelity=base, rows=chan,
                                     edge_lifetime_us_for_added_infidelity_1e_3=need)
    # (e) coherence bound from electron switching
    E = pr.E
    idle = []
    for tau_c, pexc in ((0.1, pe), (0.1, 1e-4), (1e3, pe)):
        T2_bound = tau_c / pexc
        ts = np.array([.1, .3, 1., 3.]) * T2_bound
        idle.append(dict(tau_c_us=tau_c, p_e=pexc, T2_bound_us=T2_bound, no_jump_at_T2=float(no_jump_probability(T2_bound, tau_c, pexc)),
                         idle_times_us=ts.tolist(), idle_fidelity_stationary=[idle_telegraph_exact(E, float(t), tau_c, pexc) for t in ts]))
    rec['coherence_bound'] = dict(note='free evolution, electron in its stationary mixture, common nuclear reference (the two branches dephase at A_z per unit m)',
                                  rows=idle, T2_bound_thermal_us=0.1 / pe, thermal_k_up_per_us=pe / 0.1)
    (OUT / 'relaxation_study.json').write_text(json.dumps(rec, indent=2))
    j = rec['jump_flip_probability']
    print('FLIP per electron jump: mean %.2e max %.2e (transverse only max %.2e); leading order max %.2e' % (j['mean'], j['max'], j['transverse_only_max'], max(j['leading_order_lower'])))
    for r in rows:
        print('KORRINGA T1e %.1f us: jump rate %.3f /us, %.1f jumps/gate, nuclear lifetime edge %.1f ms, flip prob/gate (max) %.2e' % (
            r['electron_T1_us'], r['electron_jump_rate_per_us'], r['jumps_per_gate'], r['nuclear_lifetime_edge_ms'], r['nuclear_flip_probability_per_gate_max']))
    i = rec['implied_by_measured_lifetime']
    print('IMPLIED: model rate/measured %.0f; max jump rate %.4f /us; tau_c >= %.2f us; jumps/gate <= %.2f' % (i['model_over_measured_rate'], i['max_electron_jump_rate_per_us'], i['equivalent_tau_c_us'], i['max_jumps_per_gate']))
    for c in chan:
        print('RELAX edge lifetime %.3g us: added infidelity %.3e (coefficient %.3f)' % (c['edge_lifetime_us'], c['added_infidelity'], c['coefficient']))
    print('T2 bound thermal: %.2f us' % (0.1 / pe))


if __name__ == '__main__':
    main()
