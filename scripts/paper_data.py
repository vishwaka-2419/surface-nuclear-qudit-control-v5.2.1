"""Shared access to the archived results for the figure and table builders.

Pure data handling: reads results/*.json|csv and combines them into the small tables
used by scripts/build_figures.py and scripts/build_tables.py.  No plotting.
"""
import sys, json
from pathlib import Path
import numpy as np
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / 'src'))
from qudit_control.model import MU_B, Parameters
from qudit_control.requirements import electron_splitting, K_PER_MHZ
R = ROOT / 'results'


def j(name):
    return json.loads((R / f'{name}.json').read_text())


def _load(path):
    return json.loads(path.read_text()) if path.exists() else None


NOMP = Parameters(**j('nominal_N_B1.6_dual')['config']['parameters'])
NU16 = electron_splitting(1.6, NOMP)
OMEGA_PER_U = MU_B * NOMP.g_t / NOMP.gamma          # electron Rabi frequency per unit of the waveform u

NOMINAL_CASES = [('nominal_N_B1.03_dual', '1.03 T\n14 tones'), ('nominal_N_B1.35_dual', '1.35 T\n14 tones'), ('nominal_N_B1.6_dual', '1.6 T\n14 tones'),
                 ('nominal_N_B1.714_dual', '1.714 T\n14 tones'), ('nominal_nuclear_B1.6_single', '1.6 T\n7 tones')]



COMP_CASES = [('composable_N_B1.6_dual', '1.6 T\n14 tones', 'nominal_N_B1.6_dual'), ('composable_N_B1.6_single', '1.6 T\n7 tones', 'nominal_nuclear_B1.6_single'),
              ('composable_N_B1.03_dual', '1.03 T\n14 tones', 'nominal_N_B1.03_dual'), ('composable_N_B1.714_dual', '1.714 T\n14 tones', 'nominal_N_B1.714_dual'),
              ('composable_N_B1.35_dual', '1.35 T\n14 tones', 'nominal_N_B1.35_dual')]


def seq_of(v, idle):
    return [q for q in v['sequences'] if q.get('idle_us') == idle][0]


def shift_record(name):
    p = R / f'validation_{name}.json'
    if not p.exists():
        return None
    v = json.loads(p.read_text()); u2 = v['resources']['real_waveform_rms_MHz'] ** 2
    so = v.get('second_order_physical')
    sh = [abs(np.diff(s)).mean() * 1e3 for s in so['mean_diagonal_shift_MHz']] if so else None
    return dict(name=name, u2_MHz2=u2, omega2_MHz2=u2 * OMEGA_PER_U ** 2, shift_kHz=max(sh) if sh else None,
                linear_projected=v['physical_projected']['worst'] if 'physical_projected' in v else v.get('linear_projected', {}).get('worst'),
                full=v['full_electron'][-1]['worst'], second_order=so['worst'] if so else None)


def operator_table():
    cases = [('electron', 'single', 'RF acts on the\nelectron, 7 tones'), ('electron', 'dual', 'RF acts on the\nelectron, 14 tones'),
             ('magnetic', 'single', 'RF magnetic\nfield, 7 tones'), ('magnetic', 'dual', 'RF magnetic\nfield, 14 tones')]
    rows = []
    for mech, act, lab in cases:
        lin = shift_record(f'nominal_{mech}_B1.6_{act}'); trk = shift_record(f'tracked_{mech}_B1.6_{act}'); old = shift_record(f'stark_{mech}_B1.6_{act}')
        rows.append(dict(label=lab, mechanism=mech, tones=7 if act == 'single' else 14, linear_projected=lin['linear_projected'], linear_full=lin['full'],
                         linear_u2=lin['u2_MHz2'], linear_shift_kHz=(old or {}).get('shift_kHz'),
                         tracked_full=trk['full'] if trk else np.nan, tracked_u2=trk['u2_MHz2'] if trk else np.nan, tracked_shift_kHz=trk['shift_kHz'] if trk else np.nan,
                         tracked_second_order=trk['second_order'] if trk else np.nan, untracked_second_order_design_full=old['full'] if old else np.nan))
    return pd.DataFrame(rows)


def shift_slopes():
    """Comb shift per unit of <u^2>: exact second order (from the K blocks) and the leading-order formula."""
    from qudit_control.extended import ExtendedProblem
    from qudit_control.virtual_electron import second_order_blocks
    prE = ExtendedProblem(B=1.6, p=NOMP, T=12., amax=.05, ncoef=14, dt=.05, active=(0, 1), mechanism='electron')
    K = second_order_blocks(prE)
    exact = float(np.mean([np.abs(np.diff(np.real(np.diag(K[s])))) for s in (0, 1)]))
    return exact, OMEGA_PER_U ** 2 * NOMP.A_z / (4 * NU16 ** 2)


def comb_coefficients():
    """Comb detuning of the lower-state comb per unit of each error axis (kHz per kHz, mT, mT, degree)."""
    rec = j('tip_field_sensitivity'); c = rec['coefficients']
    return dict(A_z=c['A_z']['lower_mean'], B=c['B']['lower_mean'], B_tip=c['B_tip']['lower_mean'], tip_angle=1e3 * c['tip_angle']['lower_mean']), rec


def error_budget():
    """Separate diagnostic comparisons at 1.6 T, not a joint device error budget.

    Durations, pulse designs and phase-reference choices differ and are labelled.
    Tip-noise values include the coherent baseline on both sides. Relaxation is
    explicitly an added error in an illustrative ladder-rate model.
    """
    rows = []
    v7 = j('validation_nominal_nuclear_B1.6_single'); v14 = j('validation_nominal_N_B1.6_dual')
    rows.append(dict(key='design', label='Spectral crowding of the two combs', before=1 - v14['plain_multitone']['worst'], after=1 - v14['full_electron'][-1]['worst'],
                     before_note=r'unshaped, 12 $\mu$s', after_note=r'optimized, 12 $\mu$s'))
    comp = j('validation_composable_N_B1.6_dual'); wide = j('wide_scan_nominal_N_B1.6_dual')
    rows.append(dict(key='start', label='Reuse at any start time', before=1 - wide['worst_point_L2']['worst'], after=1 - comp['held_out_min'],
                     before_note=r'nominal, 12 $\mu$s', after_note=r'composable, 12 $\mu$s'))
    op = operator_table(); e7 = op[(op.mechanism == 'electron') & (op.tones == 7)].iloc[0]
    rows.append(dict(key='shift', label='Drive through the electron', before=1 - e7.linear_full, after=1 - e7.tracked_full, before_note=r'ignored, 12 $\mu$s', after_note=r'tracked, 12 $\mu$s'))
    rv = _load(R / 'robust_validation_nominal_N_B1.6_dual.json'); rr = _load(R / 'robust_validation_robust_N_B1.6_dual_refined.json')
    rows.append(dict(key='calibration', label=r'Calibration errors ($\pm$0.1 mT, $\pm$2 kHz, $\pm$3%)', before=1 - rv['selected_corner_physical']['worst'], after=1 - rr['selected_corner_physical']['worst'],
                     before_note=r'12-$\mu$s pulse', after_note=r'robust 48-$\mu$s pulse'))
    tn = R / 'tip_field_noise.csv'
    if tn.exists():
        t = pd.read_csv(tn); a = t[(t.pulse == 'nominal_N_B1.6_dual') & np.isclose(t.sigma_mT, 2.)]; b = t[(t.pulse == 'robust_N_B1.6_dual_refined') & np.isclose(t.sigma_mT, 2.)]
        if len(a):
            rows.append(dict(key='tipnoise', label='Tip-field noise, 2 mT r.m.s.', before=float(a.mean_infidelity.iloc[0]),
                             after=float(b.mean_infidelity.iloc[0]) if len(b) else np.nan, before_note=r'total, 12 $\mu$s', after_note=r'total, robust 48 $\mu$s'))
    tf = _load(R / 'transfer_function_summary.json')
    if tf and 'summary' in tf and 'nominal_N_B1.6_dual' in tf['summary']:
        ph = {r['level']: r for r in tf['summary']['nominal_N_B1.6_dual']['random_phase_deg']}
        if 10. in ph:
            rows.append(dict(key='transfer', label=r'Tone phase offsets, 10$^\circ$ r.m.s.', before=ph[10.]['raw_mean'], after=ph[10.]['calibrated_mean'],
                             before_note='fixed phase reference', after_note='branch tone reference'))
    tel = pd.read_csv(R / 'prepared_telegraph.csv')
    th = tel[(tel.p_exc > .1) & np.isclose(tel.tau_c_us, .1)].iloc[0]; pol = tel[np.isclose(tel.p_exc, 1e-4) & np.isclose(tel.tau_c_us, .1)].iloc[0]
    rows.append(dict(key='switching', label='Electron switching during the gate', before=1 - th.fidelity, after=1 - pol.fidelity, before_note=r'0.4 K, 100 ns; 12 $\mu$s', after_note=r'$p_e=10^{-4}$, 12 $\mu$s'))
    rel = pd.read_csv(R / 'relaxation_channel.csv'); r53 = rel[np.isclose(rel.edge_lifetime_us, 5.3e6)].iloc[0]
    rows.append(dict(key='relaxation', label='Nuclear relaxation model, $T_1=5.3$ s', before=np.nan, after=float(r53.added_infidelity), before_note='', after_note=r'added, ladder model; 12 $\mu$s'))
    return pd.DataFrame(rows)


