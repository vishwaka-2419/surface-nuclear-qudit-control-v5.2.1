"""Regenerate every table and numerical macro of the paper from the archived results.

Nothing here computes physics: the script reads results/*.json|csv and writes
  manuscript/generated/numbers.tex           numerical macros used in the text
  manuscript/generated/table_fidelities.tex  Table 1 of the main text
  supplement/generated/*.tex                 tables of the Supplementary Information
  results/key_results_summary.csv            the headline numbers in machine-readable form
Run it after any numerical study, together with scripts/build_figures.py.
Entries whose result files are missing are written as '(pending)'.
"""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1'); os.environ.setdefault('OMP_NUM_THREADS', '1')
import sys, json, math
from pathlib import Path
import numpy as np
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / 'src')); sys.path.insert(0, str(ROOT / 'scripts'))
from paper_data import (R, j, _load, NOMP, NU16, OMEGA_PER_U, K_PER_MHZ, NOMINAL_CASES, COMP_CASES, seq_of, operator_table, shift_slopes,
                        comb_coefficients, error_budget)
from qudit_control.requirements import maximum_excited_fraction
MG = ROOT / 'manuscript/generated'; SG = ROOT / 'supplement/generated'
MG.mkdir(parents=True, exist_ok=True); SG.mkdir(parents=True, exist_ok=True)
PENDING = '(pending)'
MACROS = {}
KEY = []


# ------------------------------------------------------------------ formatting helpers
def pct(x, n=3):
    return f'{100 * x:.{n}f}\\%'


def pctfloor(x, n=3):
    """Rounded down, for 'at least' statements."""
    return f'{math.floor(100 * x * 10 ** n) / 10 ** n:.{n}f}\\%'


def pct_or_inf(x, n=5):
    """Fidelities that would round to 100% are given as infidelities."""
    if 1 - x < 1e-6:
        m, e = f'{1 - x:.1e}'.split('e')
        return f'$1-F={m}\\times10^{{{int(e)}}}$'
    return pct(x, n)


def sci(x, digits=1):
    """LaTeX scientific notation, e.g. 8.9\\times10^{-4}; mantissa 1 is written as 10^{n}."""
    m, e = f'{x:.{digits}e}'.split('e'); e = int(e)
    if float(m) == 1 and digits == 0:
        return f'10^{{{e}}}'
    return f'{m}\\times10^{{{e}}}'


def infid(x):
    """Infidelity with one significant digit after the leading one, in math mode."""
    return '$' + sci(x, 1) + '$'


def table(name, caption, cols, rows, align=None, label=None, size=r'\small', colsep='4pt', resize=False, folder=SG, placement='htbp', notes=None):
    width = align or 'l' + 'r' * (len(cols) - 1)
    out = [rf'\begin{{table}}[{placement}]', r'\centering', size, r'\setlength{\tabcolsep}{' + colsep + '}', r'\caption{' + caption + '}' + (r'\label{' + label + '}' if label else '')]
    if resize:
        out.append(r'\resizebox{\textwidth}{!}{%')
    out += [r'\begin{tabular}{' + width + '}', r'\toprule', ' & '.join(cols) + r' \\', r'\midrule']
    for row in rows:
        out.append(row if isinstance(row, str) else ' & '.join(map(str, row)) + r' \\')
    out += [r'\bottomrule', r'\end{tabular}']
    if resize:
        out.append('}')
    if notes:
        out.append(r'\par\vspace{2pt}\begin{minipage}{\textwidth}\footnotesize ' + notes + r'\end{minipage}')
    out.append(r'\end{table}')
    (folder / f'{name}.tex').write_text('\n'.join(out) + '\n')


def macro(name, value):
    MACROS[name] = value


def key(metric, value, unit='fidelity'):
    KEY.append(dict(metric=metric, value=float(value), unit=unit))


# ------------------------------------------------------------------ data shared by several tables
nomrows = []
for n, lab in NOMINAL_CASES:
    v = j('validation_' + n)
    nomrows.append(dict(name=n, label=lab.replace('\n', ', '), full=v['full_electron'][-1]['worst'], projected=v['physical_projected']['worst'], plain=v['plain_multitone']['worst'],
                        peak_tone_kHz=1e3 * v['resources']['peak_tone_MHz'], halfband_MHz=v['resources']['envelope_99pct_power_halfband_MHz']))
nom = pd.DataFrame(nomrows).set_index('name')
op = operator_table()
slope_exact, slope_analytic = shift_slopes()
noise = pd.read_csv(R / 'prepared_telegraph.csv'); rr = pd.read_csv(R / 'operating_requirements.csv'); dims = pd.read_csv(R / 'dimension_transfer.csv')
unc = pd.read_csv(R / 'source_uncertainty_intervals.csv')
row16 = rr.query('B_T==1.6 and T_us==12').iloc[0]; pt = float(row16.p_thermal_04K); pe_req = float(row16.p_exc_sufficient)
comps = {n: _load(R / f'validation_{n}.json') for n, *_ in COMP_CASES}
comps['refined_N_B1.6_dual'] = _load(R / 'validation_refined_N_B1.6_dual.json')
windows = {n.replace('composable_', 'window_'): _load(R / f'validation_{n.replace("composable_", "window_")}.json') for n, *_ in COMP_CASES}
wides = {n: _load(R / f'wide_scan_{n}.json') for n in [c[2] for c in COMP_CASES] + [c[0].replace('composable_', 'window_') for c in COMP_CASES]}
SCAN_NAMES = [('nominal_N_B1.35_dual', '1.35 T, 14 tones'), ('nominal_N_B1.6_dual', '1.6 T, 14 tones'), ('nominal_nuclear_B1.6_single', '1.6 T, 7 tones'), ('nominal_N_B1.03_dual', '1.03 T, 14 tones'),
              ('nominal_N_B1.714_dual', '1.714 T, 14 tones'), ('tracked_electron_B1.6_single', '1.6 T, 7 tones, electron-mediated, tracked'), ('robust_N_B1.6_dual_refined', r'1.6 T, 14 tones, robust 48 $\mu$s')]
scans = {n: _load(R / f'start_time_{n}.json') for n, _ in SCAN_NAMES}
trk_rob = {n: _load(R / f'tracked_robustness_{n}.json') for n in ('tracked_electron_B1.6_single', 'tracked_electron_B1.6_dual')}
robv = {}
ROB_NAMES = [('nominal_N_B1.6_dual', 'Designed without errors, 14 tones'), ('nominal_nuclear_B1.6_single', 'Designed without errors, 7 tones'), ('robust_N_B1.6_dual_seed1', 'Axis ensemble, start 1, 14 tones'),
             ('robust_N_B1.6_dual_seed2', 'Axis ensemble, start 2, 14 tones'), ('robust_N_B1.6_dual_seed3', 'Axis ensemble, start 3, 14 tones'), ('robust_N_B1.6_single_seed1', 'Axis ensemble, 7 tones'),
             ('robust_N_B1.6_dual_corners', 'All corners, 14 tones'), ('robust_N_B1.6_dual_refined', 'Refined on all corners, 14 tones')]
for n, _ in ROB_NAMES:
    robv[n] = _load(R / f'robust_validation_{n}.json')
coeff, tiprec = comb_coefficients()
LAW = tiprec['detuning_infidelity_coefficient']


# ====================================================================================
# TABLES OF THE SUPPLEMENTARY INFORMATION (existing analyses)
# ====================================================================================
strows = []
for n, lab in SCAN_NAMES:
    sc = scans.get(n)
    if not sc:
        continue
    ws = [z['worst'] for z in sc['scan']]; fullw = sc['full'][0]['worst'] if sc['full'] else None
    seq = sc['sequences'][0] if sc['sequences'] else None
    strows.append([lab, pct(ws[0], 4), pct(min(ws), 3), pct(float(np.median(ws)), 3), pct(fullw, 3) if fullw else '--', pct(seq['full_worst'], 3) if seq and seq.get('full_worst') else '--'])
table('starttime_table', r'Start-time dependence of the pulses designed for one start time (24 start times in $[0,10]\,\mu$s): fidelity at $t_0=0$, minimum and median over the start times (L2; L3 for the tracked pulse), '
      r'complete-model fidelity at the worst start time (L4), and two consecutive pulses against $G^2$ (L4).', ['Pulse', '$t_0=0$', 'Minimum', 'Median', 'Worst (L4)', 'Two pulses (L4)'], strows, 'lrrrrr', label='tab:starttime')

wrows = []
for n, lab, nomn in COMP_CASES:
    wn = n.replace('composable_', 'window_'); wv = windows.get(wn); ww = wides.get(wn); nw = wides.get(nomn)
    if not (wv and ww):
        continue
    wrows.append([lab.replace('\n', ', '), pct(wv['held_out_min'], 3), pct(ww['audit_points'][0]['worst'], 3), pct(ww['audit_points'][1]['worst'], 3), pct(ww['scan_min'], 3),
                  pct(ww['worst_point_L2']['worst'], 3), pct(ww['worst_point_full']['worst'], 3), pct(nw['worst_point_L2']['worst'], 3) if nw else '--'])
table('window_table', r'Pulses trained on eight start times within $[0,10]\,\mu$s. \emph{Window min}: minimum over 24 other start times in the same window (L2); $43.4$ and $769.6\,\mu$s: fidelity at the two start times '
      r'of the external check (L2); \emph{Scan}: minimum of a 400-point scan over $[0,100]$~ms (L1); \emph{Worst}: the scanned minimum propagated again at L2 and L4; \emph{One start time}: the worst scanned point of the pulse designed for $t_0=0$ over the same range (L2).',
      ['Pulse', 'Window min', r'$43.4\,\mu$s', r'$769.6\,\mu$s', 'Scan (L1)', 'Worst (L2)', 'Worst (L4)', 'One start time (L2)'], wrows, 'lrrrrrrr', label='tab:window', size=r'\footnotesize', colsep='3.5pt')

crows = []; srows = []
for n, lab, nomn in COMP_CASES + [('refined_N_B1.6_dual', '1.6 T, 14 tones (24 start times)', 'nominal_N_B1.6_dual')]:
    v = comps.get(n)
    if not v:
        continue
    seq0 = seq_of(v, 0.); seq1 = seq_of(v, 1.37); seqL = seq_of(v, 1000.37); seq3 = seq_of(v, '0.73,2.38'); seq3w = seq_of(v, '87.3,1926.4')
    crows.append([lab.replace('\n', ', '), pct(v['full_electron'][0]['worst'], 4), pct(v['held_out_min'], 3), pct(v['held_out_median'], 3), pct(v['design_mesh_scan']['min'], 3),
                  pct(v['design_mesh_scan']['worst_point_L2']['worst'], 3), pct(v['full_electron'][1]['worst'], 3)])
    srows.append([lab.replace('\n', ', '), pct(seq0['full_worst'], 3), pct(seq1['worst'], 3), pct(seqL['worst'], 3), pct(seq3['worst'], 3), pct(seq3w['worst'], 3)])
table('composable_table', r'Start-time tests of the composable pulses, trained on sixteen start times drawn from $[0,100]$~ms (last row: the $1.6$-T fourteen-tone case trained again with 24 start times and up to 1200 iterations). '
      r'Columns: complete-model fidelity at $t_0=0$ (L4); minimum and median over 48 start times that were not used in training (L2); minimum of a 400-point scan (L1) and that start time propagated again at L2; '
      r'complete-model fidelity at the worst of the 48 start times (L4).', ['Pulse', '$t_0=0$ (L4)', 'Min. (L2)', 'Median (L2)', 'Scan (L1)', 'Scan (L2)', 'Worst (L4)'], crows, 'lrrrrrr', label='tab:composable', resize=True)
table('sequence_table', r'Sequences of the composable pulses, each compared with the product of the ideal gates. \emph{2, no idle}: two pulses without idle time (complete 16-level propagators composed, L4); '
      r'\emph{2, idle 1.37/1000 $\mu$s}: two pulses separated by an idle time of $1.37$ or $1000.37\,\mu$s (L2); \emph{3, short}: three pulses starting at $0$, $12.73$ and $27.11\,\mu$s (idle times $0.73$ and $2.38\,\mu$s, L2); '
      r'\emph{3, long}: three pulses starting at $0$, $99.3$ and $2037.7\,\mu$s (idle times $87.3$ and $1926.4\,\mu$s, L2).', ['Pulse', '2, no idle (L4)', r'2, idle 1.37 $\mu$s', r'2, idle 1000 $\mu$s', '3, short', '3, long'], srows, 'lrrrrr', label='tab:sequences')

trrows = []
for n, lab in (('tracked_electron_B1.6_single', '7 tones'), ('tracked_electron_B1.6_dual', '14 tones')):
    r_ = trk_rob.get(n)
    if not r_:
        continue
    gm = {g['gain']: g['worst'] for g in r_['gain']}; ax = {a_['axis']: a_['worst'] for a_ in r_['axes']}
    trrows.append([lab, pct(gm[1.0], 4), pct(gm[0.97], 2), pct(gm[1.03], 2), pct(min(ax['B-'], ax['B+']), 3), pct(min(ax['k-'], ax['k+'], ax['A-'], ax['A+']), 3), pct(r_['worst_corner']['worst'], 2),
                   pct(r_['worst_corner_full']['worst'], 2) if r_.get('worst_corner_full') else '--'])
table('tracked_robustness_table', r'Unchanged shift-tracked pulses for the electron-mediated drive over the residual-error set (L3 unless stated): without errors, with an amplitude error of $\pm3\%$, worst of the two field end points, '
      r'worst of the four hyperfine and quadrupole end points, worst of the sixteen corners, and the worst corner in the complete model (L4).', ['Pulse', 'No error', r'$-3\%$', r'$+3\%$', r'$\pm0.1$ mT', r'$\pm2$ kHz', 'Worst corner', 'Worst corner (L4)'],
      trrows, 'lrrrrrrr', label='tab:trackedrobust')

allnom = []; resrows = []
for p in sorted(R.glob('validation_nominal*.json')) + sorted(R.glob('validation_selective*.json')):
    v = json.loads(p.read_text()); n = v['name']; cfg = j(n)['config']; mech = cfg.get('mechanism', 'nuclear'); act = len(cfg['active']); b_ = cfg['B']; kind = 'selective' if n.startswith('selective') else 'rotation'
    lab = {'nuclear': 'Direct', 'electron': 'Electron-mediated', 'magnetic': 'Magnetic'}[mech] + f', {b_:g} T, {7 * act} tones' + (' (single transition)' if kind == 'selective' else '')
    allnom.append([lab, f'{cfg["T"]:g}', pct_or_inf(v['physical_projected']['worst'], 5), pct_or_inf(v['full_electron'][-1]['worst'], 5), pct(v['plain_multitone']['worst'], 4) if v.get('plain_multitone') else '--'])
    r0 = v['resources']; resrows.append([lab, f'{1000 * r0["peak_tone_MHz"]:.1f}', f'{1000 * r0["peak_rss_MHz"]:.1f}', f'{r0["fluence_MHz2_us"]:.4f}', f'{r0["envelope_99pct_power_halfband_MHz"]:.3f}'])
table('nominal_table', r'Independent tests of the pulses designed for one start time and without the comb shift. \emph{L2}: adaptive propagation of the real waveform in the eight nuclear levels of each electron state; \emph{L4}: propagation of the complete '
      r'driven 16-level Hamiltonian with leakage counted as error; \emph{Unshaped}: multitone pulse with constant amplitudes (L2). For the electron-mediated and magnetic drives the L2 model does not contain the comb shift, which is why L4 differs '
      r'(Supplementary Note~\ref{sec:stark}). The last row is the rotation of a single transition; fidelities that would round to $100\%$ are given as infidelities.', ['Drive, field, tones', r'$T$ ($\mu$s)', 'L2', 'L4', 'Unshaped'], allnom, 'lrrrr', label='tab:nominal')
table('resource_table', r'Resources of each waveform of Supplementary Table~\ref{tab:nominal} on a 1-ns grid: peak raw envelope coefficient $|a_j|$ and peak root-sum-square of the raw envelopes (kHz), fluence of the raw envelopes (MHz$^2\,\mu$s), '
      r'and the half-width of the band that contains $99\%$ of the envelope power (MHz). These are nuclear-equivalent field coefficients, not effective nuclear rotation or electron Rabi frequencies.', ['Drive, field, tones', r'Raw $a_{\rm peak}$', 'RSS peak', 'Fluence', 'Half-band'], resrows, 'lrrrr', label='tab:resources')

CASES = [('electron', 'single', 'Electron-mediated, 7 tones'), ('electron', 'dual', 'Electron-mediated, 14 tones'), ('magnetic', 'single', 'Magnetic, 7 tones'), ('magnetic', 'dual', 'Magnetic, 14 tones')]
st = []
for mech, act, lab in CASES:
    lin = j(f'validation_nominal_{mech}_B1.6_{act}'); o = _load(R / f'validation_stark_{mech}_B1.6_{act}.json'); nw = _load(R / f'validation_tracked_{mech}_B1.6_{act}.json')
    st.append([lab, pct(lin['physical_projected']['worst'], 4), pct(lin['full_electron'][-1]['worst'], 2), pct(o['second_order_physical']['worst'], 2) if o else '--',
               f'{-np.mean(nw["carrier_offset_kHz"]):.1f}' if nw else '--', pct(nw['second_order_physical']['worst'], 4) if nw else '--', pct(nw['full_electron'][-1]['worst'], 4) if nw else '--'])
table('stark_table', r'Drives that act on the electron, $1.6$~T, $12\,\mu$s. \emph{Shift ignored}: design with the projected drive, evaluated in its own model (L2) and in the complete model (L4). \emph{Fixed tones}: design with the second-order term but with the '
      r'tones and the target left at the unshifted frequencies (L3; the complete-model values differ by less than $0.1\%$). \emph{Tracked}: tones moved by the listed mean shift and target defined in the frame of the moved tones (L3 and L4).',
      ['Drive, tones', 'Shift ignored (L2)', 'Shift ignored (L4)', 'Fixed tones (L3)', 'Shift (kHz)', 'Tracked (L3)', 'Tracked (L4)'], st, 'lrrrrrr', label='tab:stark', size=r'\footnotesize', resize=True)

rt = []
for n, lab in ROB_NAMES:
    v = robv.get(n)
    if not v:
        continue
    cfg = j(n)['config']
    rt.append([lab, f'{cfg["T"]:g}', pct(v['nominal_physical']['worst'], 3), pct(v['corner_rwa_min'], 3), pct(v['heldout_rwa_min'], 3), pct(v['selected_corner_physical']['worst'], 3)])
table('robust_table', r'Calibration tests at $1.6$~T over the residual-error set of the main text. \emph{No error}: L2 at the design point; \emph{worst corner} and \emph{worst interior point}: minima over the sixteen corners and over 128 interior points '
      r'(L1 on a finer grid); last column: L2 at the corner selected as worst. None of these values is a guarantee over the continuous set.', ['Pulse', r'$T$ ($\mu$s)', 'No error', 'Worst corner', 'Worst interior point', 'Worst corner (L2)'], rt, 'lrrrrr', label='tab:robust', resize=True)

nt = [[f'{row.p_exc:.5g}', f'{row.tau_c_us:g}', f'{row.fidelity:.7f}', f'{row.sem:.2g}', f'{row.nojump_probability:.5g}'] for row in noise.itertuples()]
table('noise_table', r'Gate fidelity for an electron that is prepared in its lower state and switches at random ($1.6$~T, $12\,\mu$s, seven tones). Each point uses 8192 trajectories with at least one flip; the contribution without flips is exact within the model. '
      r'The uncertainty is the standard error of the Monte Carlo average; $P_0$ is the probability of no flip.', ['$p_e$', r'$\tau_c$ ($\mu$s)', '$F$', 'Standard error', '$P_0$'], nt, label='tab:noise')
reqr = [[f'{row.B_T:g}', f'{row.T_us:g}', f'{row.p_exc_sufficient:.3g}', f'{row.temperature_sufficient_mK:.1f}', f'{row.motional_tau_fs:.3g}'] for row in rr.itertuples()]
table('requirements_table', r'Largest excited fraction allowed by the bound of the main text for $\tau_c=0.1\,\mu$s, a total error of $1\%$ and a pulse error of $0.1\%$; the temperature of a thermal electron with that excited fraction; and the correlation time that '
      r'motional narrowing would need at the thermal population of $0.4$~K.', ['$B$ (T)', r'$T$ ($\mu$s)', '$p_e$ allowed', '$T_e$ (mK)', r'$\tau_c$ for narrowing (fs)'], reqr, label='tab:req')
table('dimension_table', 'The same pulse construction for synthetic ladders with $d=6$, $8$ and $10$ levels at equal bound on the total envelope. The ladders are not assigned to physical systems.', ['$d$', '$I$', 'Tones', r'$a_{\max}$ (kHz)', 'Fidelity (L2)'],
      [[str(int(z.d)), f'{z.I:g}', str(int(z.J)), f'{1000 * z.amax_MHz:.2f}', pct(z.physical_fidelity, 5)] for z in dims.itertuples()], label='tab:dim')
diag = _load(R / 'diagonal_output_diagnostic.json')
if diag:
    dr = []
    for v in diag:
        if 'best_diagonal_output_fidelities' not in v:
            continue
        lab = ('Electron-mediated' if 'electron' in v['name'] else 'Magnetic') + (', 7 tones' if 'single' in v['name'] else ', 14 tones')
        dr.append([lab, pct(v['worst'], 2), pct(min(v['best_diagonal_output_fidelities']), 2)])
    table('diagonal_table', r'Diagnostic for the pulses designed without the comb shift: fidelity to the fixed target, and the best fidelity that a final diagonal phase correction fitted to the simulated output could reach. The fitted correction is not used anywhere else.',
          ['Drive, tones', 'Fixed target', 'Best final diagonal'], dr, label='tab:diag')
ur = unc[unc.sigma_k47_MHz > 1]
table('source_uncertainty_table', r'Field of the first maximum of the comb separation when the quadrupole coupling is varied over the conservative sensitivity interval ($Q_{zz}=-2.9\pm0.8$~MHz for $^{47}$Ti, i.e.\ $\sigma(\kappa_{47})=16$~MHz), for the retained nominal nuclear $g$ factor '
      r'and for the single-atom fit. The intervals combine end-point ranges and are not statistical confidence intervals.', ['Nuclear $g$ factor', r'$\sigma(\kappa_{49})$ (MHz)', 'Nominal field (T)', 'Range (T)'],
      [['retained nominal ($0.3147$)' if z.source_gamma == 'bulk_coefficient' else r'single-atom fit ($0.37\pm0.04$)', f'{z.sigma_k49_MHz:.1f}', f'{z.B_r1_T:.3f}', f'{z.B_lower_T:.3f}--{z.B_upper_T:.3f}'] for z in ur.itertuples()], 'lrrr', label='tab:unc')


# ====================================================================================
# NEW TABLES OF THE SUPPLEMENTARY INFORMATION
# ====================================================================================
table('levels_table', 'Levels of validation. Each number in the paper is labelled by the most complete model in which it was computed.', ['Level', 'Model', 'Use'], [
    r'L1 & Rotating-wave Hamiltonian of the eight nuclear levels of each electron state on the time grid of the optimizer ($12.5$-ns cells, cell-averaged detunings) & Pulse design; scans over many start times; corner and interior tests of the robust pulses; electron-switching and dephasing channels \\',
    r'L2 & Adaptive integration of the real waveform, counter-rotating terms included, in the same eight levels & Independent check of every pulse; start-time tests; sequences; calibration, tip-field and transfer-function scans \\',
    r'L3 & L2 plus the second-order term $u^2K_s$ of virtual electron transitions & Design and tests of pulses for drives that act on the electron \\',
    r'L4 & Propagation of the complete driven 16-level Hamiltonian with exact matrix exponentials on time steps of $50$~ps ($25$~ps for drives that act on the electron; convergence checked down to $6.25$~ps); leakage counted as error & Final check of single gates and of selected start times, sequences and scan points \\'],
    align=r'lp{.47\textwidth}p{.38\textwidth}', label='tab:levels')

# ---- tone number
tn = _load(R / 'tone_number_study.json')
if tn:
    sm = pd.DataFrame(tn['summary']).sort_values('n_tones', ascending=False)
    rows = [[str(int(z.n_tones)), str(int(z.n_subsets)), pct(z.best_L2_fidelity, 3 if z.n_tones < 7 else 4), pct(z.best_block_bound, 3), pct(z.max_block_bound, 3), pct(z.median_L2_fidelity, 2), pct(z.worst_L2_fidelity, 2),
             ', '.join(f'{tn["all_carriers_MHz"][k]:.1f}' for k in range(7) if k not in z.best_tones) or '--'] for z in sm.itertuples()]
    table('tones_table', r'Number of tones (prepared electron, $1.6$~T, $12\,\mu$s, direct drive, L2). For every subset of the seven tones the pulse was optimized again. \emph{Best}: highest fidelity among the subsets; \emph{its limit}: the limit for that subset when '
          r'transitions without a tone are not driven at all; \emph{highest limit}: the largest such limit among the subsets; \emph{median} and \emph{worst} over the subsets; last column: frequencies of the tones left out in the best subset.',
          ['Tones', 'Subsets', 'Best', 'Its limit', 'Highest limit', 'Median', 'Worst', 'Tones left out (MHz)'], rows, 'rrrrrrrl', label='tab:tones', size=r'\footnotesize')
    s6 = sm[sm.n_tones == 6].iloc[0]; s5 = sm[sm.n_tones == 5].iloc[0]
    macro('SixToneBestPercent', pct(s6.best_L2_fidelity, 1)); macro('SixToneBoundPercent', f'{100 * s6.max_block_bound:.0f}\\%'); macro('FiveToneBestPercent', f'{100 * s5.best_L2_fidelity:.0f}\\%')
    key('best_six_tone_fidelity_L2', s6.best_L2_fidelity); key('six_tone_block_limit', s6.max_block_bound); key('best_five_tone_fidelity_L2', s5.best_L2_fidelity)
else:
    for m in ('SixToneBestPercent', 'SixToneBoundPercent', 'FiveToneBestPercent'):
        macro(m, PENDING)

# ---- gate duration
gd = R / 'gate_duration_study.csv'
DUR_CASES = [('7 tones, 1.6 T', 'DurSingleMinT'), ('14 tones, 1.6 T', 'DurDualMinT'), ('14 tones, 1.35 T', 'DurCrossMinT')]
if gd.exists():
    g = pd.read_csv(gd); Ts = sorted(g.T_us.unique())
    rows = []
    for T in Ts:
        row = [f'{T:g}', f'{600 / T:.0f}']
        for case, _ in DUR_CASES:
            z = g[(g.case == case) & np.isclose(g.T_us, T)]
            row.append(infid(float(z.L2_infidelity.iloc[0])) if len(z) else '--')
        z = g[(g.case == '7 tones, 1.6 T') & np.isclose(g.T_us, T)]
        row.append(f'{float(z.halfband_MHz.iloc[0]):.2f}' if len(z) else '--')
        rows.append(row)
    table('duration_table', r'Gate duration (direct drive, L2). Pulses were optimized for each duration $T$ with the amplitude limit $a_{\max}=0.6/T$ per tone, which keeps the same headroom above the rotation rate $1/4T$ as at $12\,\mu$s. Columns: infidelity for a prepared electron '
          r'at $1.6$~T (7 tones) and for an unknown electron state at $1.6$~T and $1.35$~T (14 tones), and the half-width of the band that contains $99\%$ of the envelope power of the seven-tone pulse.',
          [r'$T$ ($\mu$s)', r'$a_{\max}$ (kHz)', '7 tones, 1.6 T', '14 tones, 1.6 T', '14 tones, 1.35 T', 'Half-band (MHz)'], rows, 'rrrrrr', label='tab:duration')
    for case, name in DUR_CASES:
        z = g[g.case == case].sort_values('T_us'); ok = z[z.L2_infidelity < 1e-3]
        # shortest duration from which every longer duration also stays below 1e-3
        good = None
        for T in sorted(z.T_us, reverse=True):
            if float(z[np.isclose(z.T_us, T)].L2_infidelity.iloc[0]) < 1e-3:
                good = T
            else:
                break
        macro(name, f'{good:g}' if good is not None and len(z) == len(Ts) else PENDING)
        if good is not None:
            key(f'shortest_duration_below_1e-3_{case}', good, 'us')
else:
    for _, name in DUR_CASES:
        macro(name, PENDING)

# ---- single-tone sequence
gv = j('single_tone_decomposition')
macro('GivensCount', str(gv['n_two_level_rotations'])); macro('GivensTimeBound', f'{gv["total_duration_at_bound_us"]:.0f}'); macro('GivensTimeSame', f'{gv["total_duration_at_multitone_amplitude_us"]:.0f}')
steps = pd.DataFrame(gv['steps']); per = steps.groupby('link').agg(n=('angle_rad', 'size'), angle=('angle_rad', 'sum'), t=('duration_at_bound_us', 'sum')).reset_index().sort_values('link')
table('single_table', r'Sequential alternative to the multitone pulse: factorization of $G$ into rotations of two neighbouring levels, each driven by one resonant tone. Transition $k$ connects the levels $m=7/2-k$ and $m=5/2-k$. The duration assumes rectangular pulses at the amplitude '
      rf'limit of $50$~kHz and no gaps; the total is ${gv["total_duration_at_bound_us"]:.1f}\,\mu$s for {gv["n_two_level_rotations"]} rotations, and ${gv["total_duration_at_multitone_amplitude_us"]:.0f}\,\mu$s at the amplitude of $20.8$~kHz per tone that the $12$-$\mu$s multitone pulse needs on average.',
      ['Transition $k$', 'Rotations', r'Sum of angles ($\pi$)', r'Duration at $50$ kHz ($\mu$s)'], [[str(int(z.link)), str(int(z.n)), f'{z.angle / np.pi:.2f}', f'{z.t:.2f}'] for z in per.itertuples()], 'rrrr', label='tab:single')

# ---- other drive operator and published parameters
hf = j('hyperfine_drive_study'); pub = j('published_parameters_check')
rows = []
for kname, lab in (('hyperfine_B1.6_single', '7 tones'), ('hyperfine_B1.6_dual', '14 tones')):
    h = hf[kname]
    rows.append([lab, pct(h['direct_pulse_unchanged_L2'], 1), pct(h['sign_adapted_L4'], 4), pct(h['reoptimised_L4'][-1]['fidelity'], 4)])
table('hyperfine_table', r'Hyperfine-modulation drive $O_H=2S_z\otimes I_x$ at $1.6$~T, $12\,\mu$s. \emph{Unchanged}: the pulse designed for the direct drive applied without change (L2); \emph{sign adapted}: the same envelopes with the sign of the tones of the lower-state comb reversed (L4); '
      r'\emph{optimized again}: optimization for $O_H$ started from the sign-adapted pulse (L4).', ['Pulse', 'Unchanged', 'Sign adapted', 'Optimized again'], rows, 'lrrr', label='tab:hyperfine')
macro('HfSinglePercent', pct(hf['hyperfine_B1.6_single']['reoptimised_L4'][-1]['fidelity'], 4)); macro('HfDualPercent', pct(hf['hyperfine_B1.6_dual']['reoptimised_L4'][-1]['fidelity'], 3))
macro('PubSinglePercent', pct(pub['cases'][0]['L4_fidelity'], 4)); macro('PubDualPercent', pct(pub['cases'][1]['L4_fidelity'], 3))
sp = pd.DataFrame(pub['spectrum'])
rows = []
for B in sorted(sp.B_T.unique()):
    a = sp[(sp.B_T == B) & (sp.set == 'nominal')].iloc[0]; b = sp[(sp.B_T == B) & (sp.set == 'published')].iloc[0]
    rows.append([f'{B:g}', f'{a.inter_comb_MHz:.2f}', f'{b.inter_comb_MHz:.2f}'])
table('published_table', rf'Nominal parameter set ($A_z=130$~MHz, $\kappa_{{49}}={pub["nominal"]["kappa49"]:.1f}$~MHz) and the central values of the published single-atom fit ($A_z=132.4$~MHz, $Q_{{zz}}=-2.9$~MHz, i.e.\ $\kappa_{{49}}={pub["published"]["kappa49"]:.1f}$~MHz): '
      rf'distance between the two combs at the two fields of the readout experiments. The comb crossing nearest to these fields lies at ${sp[sp.set == "nominal"].crossing_fields_T.iloc[0][1]:.3f}$~T for the nominal set and at ${sp[sp.set == "published"].crossing_fields_T.iloc[0][1]:.3f}$~T for the published values. Pulses optimized for the published values at $1.6$~T reach {pct(pub["cases"][0]["L4_fidelity"], 4)} (7 tones) and {pct(pub["cases"][1]["L4_fidelity"], 4)} (14 tones) in the complete model (L4).',
      ['$B$ (T)', 'Nominal (MHz)', 'Published values (MHz)'], rows, 'rrr', label='tab:published')

# ---- 60-us gate through the electron
slow = _load(R / 'slow_gate_study_electron_T60.json')
if slow:
    lin = slow['linear_design']; mv = slow['carriers_moved_only']; td = slow['tracked_design']
    rows = [['Shift ignored', pct_or_inf(lin['L2_own_model'], 5), pct(lin['L3'], 3), pct(lin['L4'][-1]['fidelity'], 3), '0'],
            ['Tones moved, envelopes unchanged', '--', pct(mv['L3'], 4), pct(mv['L4'][-1]['fidelity'], 4), f'{-np.mean(mv["carrier_offset_kHz"]):.3f}'],
            ['Tracked design', '--', pct_or_inf(td['L3'], 5), pct_or_inf(td['L4'][-1]['fidelity'], 5), f'{-np.mean(td["carrier_offset_kHz"]):.3f}']]
    table('slow_table', rf'Electron-mediated drive with a ${slow["T_us"]:g}$-$\mu$s gate (seven tones, $1.6$~T; raw envelope bound $|a_j|\leq10$~kHz, corresponding to a resonant electron-tone Rabi amplitude $\Omega_j\leq97.4$~MHz). The optimized pulse uses at most '
          rf'{td["peak_tone_electron_rabi_MHz"]:.1f}~MHz of resonant electron Rabi frequency per tone and an r.m.s.\ transverse coefficient $b_e(t)$ of {td["rms_electron_rabi_MHz"]:.1f}~MHz; the comb shift is {td["adjacent_shift_kHz"]:.3f}~kHz, i.e.\ {td["accumulated_phase_deg_per_level"]:.1f}$^\circ$ of relative phase '
          r'between neighbouring levels during the gate. L2 is the model without the shift; fidelities that would round to $100\%$ are given as infidelities.', ['Pulse', 'L2', 'L3', 'L4', 'Mean tone offset (kHz)'], rows, 'lrrrr', label='tab:slow', resize=True)
    macro('SlowT', f'{slow["T_us"]:g}'); macro('SlowShift', f'{td["adjacent_shift_kHz"]:.2f}'); macro('SlowPhase', f'{td["accumulated_phase_deg_per_level"]:.0f}'); macro('SlowPeakTone', f'{td["peak_tone_electron_rabi_MHz"]:.0f}')
    macro('SlowRms', f'{td["rms_electron_rabi_MHz"]:.0f}'); macro('SlowLinearPercent', pct(lin['L4'][-1]['fidelity'], 1)); macro('SlowMovedPercent', pct(mv['L4'][-1]['fidelity'], 3)); macro('SlowTrackedPercent', pct(td['L4'][-1]['fidelity'], 5))
    # peak of the instantaneous electron transverse coefficient b_e(t), from the archived coefficients
    from qudit_control.io import load_pulse
    from qudit_control.validation import resource_metrics

    def wave(name):
        out = load_pulse(R.parent, name); r = resource_metrics(out[0], out[1])
        return r['real_waveform_rms_MHz'] * OMEGA_PER_U, r['sampled_real_waveform_peak_MHz'] * OMEGA_PER_U
    slow_rms, slow_peak = wave('slow_tracked_electron_T60')
    fast = [wave(f'tracked_{m}_B1.6_{k}') for m in ('electron', 'magnetic') for k in ('single', 'dual')]
    assert abs(slow_rms - td['rms_electron_rabi_MHz']) < .5, (slow_rms, td['rms_electron_rabi_MHz'])
    macro('SlowPeakWave', f'{slow_peak:.0f}'); macro('PeakWaveMin', f'{min(z[1] for z in fast) / 1e3:.1f}'); macro('PeakWaveMax', f'{max(z[1] for z in fast) / 1e3:.1f}')
    DEMO = 25.                                             # MHz: electron Rabi frequency of a spin flip in 20 ns (Yang et al., Science 366, 509 (2019))
    macro('DemoRabi', f'{DEMO:.0f}'); macro('DemoRms', f'{DEMO * math.sqrt(2):.0f}'); macro('DemoPeak', f'{2 * DEMO:.0f}'); macro('DemoNuclearRate', f'{1e3 * DEMO * NOMP.A_t / (2 * NU16):.0f}')
    macro('RmsRatioMin', f'{np.sqrt(op.tracked_u2.min()) * OMEGA_PER_U / (DEMO * math.sqrt(2)):.0f}'); macro('RmsRatioMax', f'{np.sqrt(op.tracked_u2.max()) * OMEGA_PER_U / (DEMO * math.sqrt(2)):.0f}')
    key('slow_gate_waveform_rms_electron_rabi_MHz', slow_rms, 'MHz'); key('slow_gate_waveform_peak_electron_rabi_MHz', slow_peak, 'MHz')
    key('slow_gate_shift_ignored_L4', lin['L4'][-1]['fidelity']); key('slow_gate_tones_moved_L4', mv['L4'][-1]['fidelity']); key('slow_gate_tracked_L4', td['L4'][-1]['fidelity']); key('slow_gate_comb_shift_kHz', td['adjacent_shift_kHz'], 'kHz')
else:
    for m in ('SlowT', 'SlowShift', 'SlowPhase', 'SlowPeakTone', 'SlowRms', 'SlowLinearPercent', 'SlowMovedPercent', 'SlowTrackedPercent', 'SlowPeakWave', 'PeakWaveMin', 'PeakWaveMax', 'DemoRabi', 'DemoRms', 'DemoPeak', 'DemoNuclearRate', 'RmsRatioMin', 'RmsRatioMax'):
        macro(m, PENDING)

# ---- sensitivity of the transition frequencies and tolerances of the 12-us gate
a = tiprec['analytic']; c = tiprec['coefficients']
tol3 = math.sqrt(1e-3 / LAW) / 12e-3; tol2 = math.sqrt(1e-2 / LAW) / 12e-3              # kHz, for T = 12 us
axes = [('External field $B$', 'B', 'mT', 1.), ('Hyperfine coupling $A_z$', 'A_z', 'kHz', 1.), (r'Tip field $B_{\rm tip}$ ($\varphi=5^\circ$)', 'B_tip', 'mT', 1.), (r'Tip-field angle $\varphi$', 'tip_angle', 'degree', 1e3)]
rows = []
for lab, ax, unit, scale in axes:
    lo = scale * c[ax]['lower_mean']; up = scale * c[ax]['upper_mean']; mag = max(abs(lo), abs(up))
    rows.append([lab, f'{lo:+.3f}', f'{up:+.3f}', f'kHz per {unit}', f'{tol3 / mag:.2g} {unit}', f'{tol2 / mag:.2g} {unit}'])
kq = c['kappa']['per_line'][0]
rows.append([r'Quadrupole coupling $\kappa$', f'{kq[0]:+.3f} to {kq[-1]:+.3f}', f'{c["kappa"]["per_line"][1][0]:+.3f} to {c["kappa"]["per_line"][1][-1]:+.3f}', 'kHz per kHz', '--', '--'])
table('sensitivity_table', rf'Shift of the nuclear transition frequencies per unit of each parameter, from derivatives of the fourteen exact frequencies at $1.6$~T (mean over the seven lines of the lower-state and of the upper-state comb), and the parameter error at which the uniform detuning '
      rf'reaches ${tol3:.2f}$~kHz ($1-F=10^{{-3}}$) and ${tol2:.2f}$~kHz ($10^{{-2}}$) for the $12$-$\mu$s gate. A change of $\kappa$ stretches the comb instead of displacing it, so no single detuning applies; its effect is given by the scans of Supplementary Fig.~\ref{{fig:calaxes}}.',
      ['Parameter', 'Lower-state comb', 'Upper-state comb', 'Unit', r'Error for $10^{-3}$', r'Error for $10^{-2}$'], rows, 'lrrlrr', label='tab:sensitivity', size=r'\footnotesize')
ang = pd.DataFrame(tiprec['angle_dependence'])
rows = [[f'{z.tip_angle_deg:g}', f'{z.tilt_deg:.2f}', f'{-z.static_shift_kHz:.2f}', f'{-z.exact_static_shift_kHz:.2f}', f'{-z.dnu_dBtip_kHz_per_mT_analytic:.3f}', f'{-z.dnu_dBtip_kHz_per_mT_exact_mean:.3f}', f'{tol3 / max(abs(z.dnu_dBtip_kHz_per_mT_exact_mean), 1e-9):.2g}']
        for z in ang.itertuples() if z.tip_angle_deg in (1., 2., 5., 8., 10., 20., 40., 60., 80., 90.)]
table('tipangle_table', r'Effect of the tip field ($67.9$~mT) at $1.6$~T as a function of its angle $\varphi$ to the external field: tilt $\theta_0$ of the electron spin, downward shift of the combs from the tilt formula and from the 16-level model (mean over the fourteen lines), '
      rf'shift per millitesla of tip field from both, and the change of the tip field that produces an error of $10^{{-3}}$ in the $12$-$\mu$s gate.', [r'$\varphi$ ($^\circ$)', r'$\theta_0$ ($^\circ$)', 'Shift, formula (kHz)', 'Shift, model (kHz)', 'Formula (kHz/mT)', 'Model (kHz/mT)', r'Change for $10^{-3}$ (mT)'],
      rows, 'rrrrrrr', label='tab:tipangle', size=r'\footnotesize', resize=True)
macro('TipTilt', f'{a["tilt_deg"]:.2f}'); macro('TipShift', f'{-1e3 * a["static_comb_shift_MHz"]:.1f}')
macro('TipShiftExact', f'{-float(ang[np.isclose(ang.tip_angle_deg, 5.)].exact_static_shift_kHz.iloc[0]):.2f}')
slope5 = abs(c['B_tip']['lower_mean']); fieldslope = abs(c['B']['lower_mean'])
macro('TipSlope', f'{slope5:.2f}'); macro('FieldSlope', f'{fieldslope:.2f}'); macro('TipSlopeRatio', f'{fieldslope / slope5:.0f}'); macro('TipAngleSlope', f'{abs(1e3 * c["tip_angle"]["lower_mean"]):.2f}')
for deg, name, fmt in ((10., 'TipSlopeTen', '.2f'), (20., 'TipSlopeTwenty', '.1f'), (80., 'TipSlopeEighty', '.0f'), (8., 'TipSlopeEight', '.2f')):
    macro(name, format(abs(float(ang[np.isclose(ang.tip_angle_deg, deg)].dnu_dBtip_kHz_per_mT_exact_mean.iloc[0])), fmt))

# tip of the single-shot readout experiment: modelled there as 197 mT at 2 degrees (Stolte et al., Nat. Commun. 16, 7785 (2025))
from dataclasses import replace as _replace
from qudit_control import sensitivity as _sens


def _comb_mean(q, B=1.6):
    f = _sens.transition_frequencies(B, q); return float(np.mean(np.r_[f[0], f[1]]))


_q = _replace(NOMP, B_tip=.197, tip_angle=2.); _h = 1e-5
_slope = (_comb_mean(_replace(_q, B_tip=.197 + _h)) - _comb_mean(_replace(_q, B_tip=.197 - _h))) / (2 * _h)      # MHz/T = kHz/mT
_shift = 1e3 * (_comb_mean(_q) - _comb_mean(_replace(_q, tip_angle=0.)))
_tilt = np.rad2deg(np.arctan2(NOMP.g_t * .197 * np.sin(np.deg2rad(2.)), NOMP.g_z * (1.6 + .197 * np.cos(np.deg2rad(2.)))))
macro('TipReadoutTilt', f'{_tilt:.2f}'); macro('TipReadoutShift', f'{abs(_shift):.1f}'); macro('TipReadoutSlope', f'{abs(_slope):.2f}')
key('tip_field_sensitivity_readout_tip_197mT_2deg_kHz_per_mT', abs(_slope), 'kHz/mT')
macro('DetTolThree', f'{tol3:.2f}'); macro('DetTolTwo', f'{tol2:.2f}'); macro('DetCoeff', f'{LAW:.0f}'); macro('GtGzRatio', f'{NOMP.g_t / NOMP.g_z:.1f}')
key('tip_tilt_deg', a['tilt_deg'], 'degree'); key('tip_static_shift_kHz', -1e3 * a['static_comb_shift_MHz'], 'kHz'); key('tip_field_slope_kHz_per_mT', slope5, 'kHz/mT'); key('external_field_slope_kHz_per_mT', fieldslope, 'kHz/mT')
key('comb_detuning_for_1e-3_12us_kHz', tol3, 'kHz'); key('comb_detuning_for_1e-2_12us_kHz', tol2, 'kHz')

# ---- unchanged pulses under tip-field changes and tip-field noise
tip = pd.read_csv(R / 'tip_field_scans.csv'); tnz = pd.read_csv(R / 'tip_field_noise.csv') if (R / 'tip_field_noise.csv').exists() else None
TIP_PULSES = [('nominal_nuclear_B1.6_single', r'12 $\mu$s, 7 tones', 'L2'), ('nominal_N_B1.6_dual', r'12 $\mu$s, 14 tones', 'L2'), ('composable_N_B1.6_dual', r'12 $\mu$s, 14 tones, composable', 'L2'),
              ('tracked_electron_B1.6_single', r'12 $\mu$s, 7 tones, electron-mediated', 'L4'), ('robust_N_B1.6_single_seed1', r'48 $\mu$s, 7 tones, robust', 'L2'), ('robust_N_B1.6_dual_refined', r'48 $\mu$s, 14 tones, robust', 'L2')]


def tip_at(name, level, axis, value):
    g = tip[(tip.pulse == name) & (tip.axis == axis) & (tip.level == level)]
    vals = [1 - float(g[np.isclose(g.offset, s * value, atol=1e-9)].fidelity.iloc[0]) for s in (-1, 1) if len(g[np.isclose(g.offset, s * value, atol=1e-9)])]
    return max(vals) if vals else None


rows = []
for n, lab, lev in TIP_PULSES:
    row = [lab + f' ({lev})', infid(tip_at(n, lev, 'B_tip', 0.))]
    for mT in (1., 2., 5. if lev == 'L4' else 6., 10.):
        v = tip_at(n, lev, 'B_tip', 1e-3 * mT); row.append(infid(v) if v is not None else '--')
    for deg in (.2, .5, 1.):
        v = tip_at(n, lev, 'tip_angle', deg); row.append(infid(v) if v is not None else '--')
    rows.append(row)
table('tipscan_table', r'Unchanged pulses when the tip field changes after calibration ($1.6$~T, nominal tip field $67.9$~mT at $5^\circ$): infidelity without change and the larger of the two infidelities for a change of the stated size in either direction, '
      r'for the magnitude and for the angle of the tip field. The column headed $\pm6$~mT gives the value at $\pm5$~mT for the electron-mediated pulse.', ['Pulse', 'No change', r'$\pm1$ mT', r'$\pm2$ mT', r'$\pm6$ mT', r'$\pm10$ mT', r'$\pm0.2^\circ$', r'$\pm0.5^\circ$', r'$\pm1^\circ$'],
      rows, 'lrrrrrrrr', label='tab:tipscan', size=r'\footnotesize', colsep='3.5pt', resize=True)
macro('TipTwoMaxInfid', sci(max(tip_at(n, 'L2', 'B_tip', 2e-3) for n in ('nominal_nuclear_B1.6_single', 'nominal_N_B1.6_dual')), 1))
g = tip[(tip.pulse == 'robust_N_B1.6_dual_refined') & (tip.axis == 'B_tip') & (np.abs(tip.offset) <= .0100001)]
macro('TipRobustTenInfid', sci(float((1 - g.fidelity).max()), 1))
if tnz is not None:
    labs = dict(TIP_PULSES and [(n, l) for n, l, _ in TIP_PULSES])
    rows = [[labs.get(z.pulse, z.pulse), f'{z.sigma_mT:g}', infid(z.nominal_infidelity), infid(z.mean_infidelity), infid(z.mean_infidelity - z.nominal_infidelity)] for z in tnz.itertuples()]
    table('tipnoise_table', r'Average infidelity for quasi-static Gaussian noise of the tip-field magnitude with standard deviation $\sigma$ (Gauss--Hermite average of the L2 infidelity over 11 nodes; tip field at $5^\circ$).',
          ['Pulse', r'$\sigma$ (mT)', 'Without noise', 'Average', 'Added by the noise'], rows, 'lrrrr', label='tab:tipnoise')
    z = tnz[(tnz.pulse == 'nominal_nuclear_B1.6_single') & np.isclose(tnz.sigma_mT, 2.)].iloc[0]; macro('TipNoiseTwo', sci(z.mean_infidelity, 0)); key('tip_noise_2mT_mean_infidelity_7tones', z.mean_infidelity, 'infidelity')
    z = tnz[(tnz.pulse == 'robust_N_B1.6_dual_refined') & np.isclose(tnz.sigma_mT, 2.)].iloc[0]; macro('TipNoiseTwoRobust', sci(z.mean_infidelity - z.nominal_infidelity, 0))
    key('tip_noise_2mT_added_infidelity_robust', z.mean_infidelity - z.nominal_infidelity, 'infidelity')
ac = R / 'tip_field_angle_check.csv'
if ac.exists():
    g = pd.read_csv(ac)
    rows = [[f'{phi:g}', f'{abs(float(h.dnu_dBtip_kHz_per_mT.iloc[0])):.3f}'] + [infid(float(h[np.isclose(np.abs(h.delta_Btip_mT), d)].infidelity.max())) for d in (.5, 1., 2.)] +
            [infid(float(h[np.isclose(np.abs(h.delta_Btip_mT), 1.)].predicted_infidelity.max()))] for phi, h in g.groupby('tip_angle_deg')]
    table('tipcheck_table', r'Check of the angle dependence with pulses optimized for other tip-field angles (seven tones, $12\,\mu$s, $1.6$~T, L2): shift of the comb per millitesla of tip field, infidelity of the unchanged pulse for a change of the tip field of $\pm0.5$, $\pm1$ and $\pm2$~mT '
          r'(larger of the two signs), and the prediction of the detuning law for $\pm1$~mT.', [r'$\varphi$ ($^\circ$)', 'Shift (kHz/mT)', r'$\pm0.5$ mT', r'$\pm1$ mT', r'$\pm2$ mT', r'Law, $\pm1$ mT'], rows, 'rrrrrr', label='tab:tipcheck')

# ---- calibration scans (L2)
cs = _load(R / 'calibration_scan_summary.json'); cal = pd.read_csv(R / 'calibration_scans_L2.csv') if (R / 'calibration_scans_L2.csv').exists() else None
CAL_PULSES = [('nominal_nuclear_B1.6_single', r'12 $\mu$s, 7 tones'), ('nominal_N_B1.6_dual', r'12 $\mu$s, 14 tones'), ('composable_N_B1.6_dual', r'12 $\mu$s, 14 tones, composable'),
              ('robust_N_B1.6_single_seed1', r'48 $\mu$s, 7 tones, robust'), ('robust_N_B1.6_dual_refined', r'48 $\mu$s, 14 tones, robust')]
if cs and cal is not None:
    def fmt_tol(v, at_zero, threshold):
        if at_zero >= threshold:
            return '--'
        vals = [x for x in v if x is not None]
        return f'{min(vals):.2g}' if vals else '$>$range'

    def fmt_off(x):
        return '0' if abs(x) < 1e-12 else f'${x:+.2g}$'
    rows = []
    for n, lab in CAL_PULSES:
        for ax, unit in (('gain', r'\%'), ('A_z', 'kHz'), ('kappa', 'kHz'), ('B', 'mT')):
            e = cs.get(f'{n}|{ax}')
            if not e:
                continue
            rows.append([lab if ax == 'gain' else '', {'gain': 'amplitude', 'A_z': '$A_z$', 'kappa': r'$\kappa$', 'B': '$B$'}[ax] + f' ({unit})', infid(e['infidelity_at_zero']), infid(e['minimum_infidelity']), fmt_off(e['offset_of_minimum']), fmt_tol(e['tolerance_1e_3'], e['infidelity_at_zero'], 1e-3), fmt_tol(e['tolerance_1e_2'], e['infidelity_at_zero'], 1e-2)])
    table('calscan_table', r'Scans of unchanged pulses along one error axis at a time (L2, 25 points per axis, dense near zero). Columns: infidelity without error; minimum of the scan and the error at which it occurs; and the smallest error, of either sign, at which the infidelity exceeds '
          r'$10^{-3}$ and $10^{-2}$ ($>$range: not exceeded within the scanned range of $\pm6\%$, $\pm6$~kHz or $\pm1$~mT; a dash: exceeded already without error).', ['Pulse', 'Axis', 'No error', 'Minimum', 'at', r'Error for $10^{-3}$', r'Error for $10^{-2}$'], rows, 'llrrrrr',
          label='tab:calscan', size=r'\footnotesize')

    def cal_at(name, axis, value):
        g = cal[(cal.pulse == name) & (cal.axis == axis) & (cal.level == 'L2')]
        return max(float(g[np.isclose(g.offset, s * value)].infidelity.iloc[0]) for s in (-1, 1))
    macro('GainOneInfid', sci(cal_at('nominal_N_B1.6_dual', 'gain', 1.), 1)); macro('GainThreeInfid', sci(cal_at('nominal_N_B1.6_dual', 'gain', 3.), 1))
    key('gain_error_1pct_infidelity_12us_14tones', cal_at('nominal_N_B1.6_dual', 'gain', 1.), 'infidelity'); key('gain_error_3pct_infidelity_12us_14tones', cal_at('nominal_N_B1.6_dual', 'gain', 3.), 'infidelity')
else:
    macro('GainOneInfid', PENDING); macro('GainThreeInfid', PENDING)

# ---- transfer function of the RF line
tf = _load(R / 'transfer_function_summary.json')
if tf:
    S = tf['summary']; rows = []
    TF_PULSES = [('nominal_nuclear_B1.6_single', '7 tones'), ('nominal_N_B1.6_dual', '14 tones'), ('composable_N_B1.6_dual', '14 tones, composable')]
    def tf_cells(kind, level):
        cells = []
        for n, _ in TF_PULSES:
            e = [z for z in S[n][kind] if np.isclose(z['level'], level)][0]
            cells += [infid(e['raw_mean']), infid(e['calibrated_mean']) if kind in ('nominal', 'random_phase_deg', 'delay_ns') else '--']
        return cells
    rows.append(['None', ''] + tf_cells('nominal', 0.))
    for kind, unit, klab in (('random_phase_deg', r'$^\circ$', 'Random phase per tone'), ('random_amplitude_percent', r'\%', 'Random amplitude per tone'), ('delay_ns', ' ns', 'Common delay'), ('amplitude_tilt_percent', r'\%', 'Amplitude tilt across the band')):
        rows.append(r'\addlinespace')
        levels = sorted({z['level'] for z in S[TF_PULSES[0][0]][kind] if not (kind == 'amplitude_tilt_percent' and z['level'] < 0)})
        for i, lev in enumerate(levels):
            rows.append([klab if i == 0 else '', f'{lev:g}{unit}'] + tf_cells(kind, lev))
    header = [r'\multicolumn{2}{l}{} & \multicolumn{2}{c}{7 tones} & \multicolumn{2}{c}{14 tones} & \multicolumn{2}{c}{14 tones, composable} \\ \cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8} Error', 'Size'] + ['Fixed', 'Tones'] * 3
    table('transfer_table', r'Sensitivity to the amplitude and phase response of the RF line (unchanged $12$-$\mu$s pulses, $1.6$~T, L2). Each tone is multiplied by a complex factor. \emph{Random}: independent Gaussian errors per tone with the stated standard deviation (mean infidelity over 16 samples); '
          r'\emph{delay}: phase proportional to the tone frequency; \emph{tilt}: amplitude varying linearly across the band by the stated total amount. \emph{Fixed}: infidelity with respect to the target $G$ in a fixed phase reference. \emph{Tones}: infidelity with respect to $G$ in the phase reference defined by the tones as they arrive, '
          r'i.e.\ a branch-dependent target $D_sGD_s^\dagger$. This reference change is operationally invisible for a stable electron branch and a complete pulse sequence with the same static phases, diagonal initial state and population readout; it does not correct an arbitrary state relative to a fixed external reference. Amplitude errors cannot be absorbed in the reference.', header, rows, 'llrrrrrr', label='tab:transfer', size=r'\footnotesize', colsep='3pt')
    n = 'nominal_N_B1.6_dual'; nomv = S[n]['nominal'][0]['raw_mean']
    ph = {e['level']: e for e in S[n]['random_phase_deg']}; am = {e['level']: e for e in S[n]['random_amplitude_percent']}
    macro('TransferPhaseLevel', '10'); macro('TransferPhaseInfid', sci(ph[10.]['calibrated_mean'], 0)); macro('TransferPhaseRawInfid', sci(ph[10.]['raw_mean'], 0))
    macro('TransferAmpLevel', '1'); macro('TransferAmpInfid', sci(am[1.]['raw_mean'], 0)); macro('TransferAmpTwoInfid', sci(am[2.]['raw_mean'], 0))
    key('transfer_phase_10deg_tone_reference_infidelity', ph[10.]['calibrated_mean'], 'infidelity'); key('transfer_phase_10deg_fixed_reference_infidelity', ph[10.]['raw_mean'], 'infidelity'); key('transfer_amplitude_1pct_infidelity', am[1.]['raw_mean'], 'infidelity'); key('transfer_amplitude_2pct_infidelity', am[2.]['raw_mean'], 'infidelity')
else:
    for m in ('TransferPhaseLevel', 'TransferPhaseInfid', 'TransferPhaseRawInfid', 'TransferAmpLevel', 'TransferAmpInfid', 'TransferAmpTwoInfid'):
        macro(m, PENDING)

# ---- electron scattering and relaxation
rl = j('relaxation_study'); rc = pd.read_csv(R / 'relaxation_channel.csv'); jf = rl['jump_flip_probability']
rows = [[f'{m:+.1f}', infid(lo) if lo > 1e-9 else '0', infid(ll) if ll > 0 else '0', infid(up) if up > 1e-9 else '0', infid(lu) if lu > 0 else '0']
        for m, lo, ll, up, lu in zip(rl['m'], jf['lower'], jf['leading_order_lower'], jf['upper'], jf['leading_order_upper'])]
table('flip_table', r'Probability that a flip of the electron spin changes the nuclear state, for an electron that starts in the lower or in the upper state with the nucleus in the level $m$ ($1.6$~T; scattering operator with equal weights of $S_x$, $S_y$ and $S_z$). '
      r'\emph{Model}: from the 16 eigenstates; \emph{leading order}: $2(A_t/2\nu_e)^2[I(I+1)-m(m\mp1)]$. The two differ because the transverse tip field mixes the levels slightly differently in the two electron states.',
      ['$m$', 'Lower state, model', 'leading order', 'Upper state, model', 'leading order'], rows, 'rrrrr', label='tab:flip')
km = pd.DataFrame(rl['korringa_model'])
rows = [[f'{z.electron_T1_us:g}', f'{z.jumps_per_gate:.1f}', f'{z.nuclear_lifetime_min_ms:.0f}--{z.nuclear_lifetime_edge_ms:.0f}', infid(z.nuclear_flip_probability_per_gate_max)] for z in km.itertuples()]
table('korringa_table', r'Rate model of electron scattering at zero bias and $0.4$~K, normalized to the stated electron lifetime: number of electron flips during a $12$-$\mu$s gate, range of the lifetimes of the eight nuclear levels, and the largest probability that the nucleus changes state during one gate. '
      r'For comparison, the measured nuclear lifetime of the level $m=-7/2$ is $5.3$~s with zero bias between probe pulses and about $0.1$~s under continuous probing.', [r'Electron lifetime ($\mu$s)', 'Flips per gate', 'Nuclear lifetimes (ms)', 'Nuclear flip per gate'], rows, 'rrrr', label='tab:korringa')
rows = [[f'{z.edge_lifetime_us * 1e-6:g}', infid(z.added_infidelity)] for z in rc.itertuples()]
table('relaxation_table', r'Infidelity added to the $12$-$\mu$s seven-tone gate in an illustrative population-relaxation model. Symmetric neighbouring-level rates are proportional to $I(I+1)-m(m\pm1)$ and normalized to the stated lifetime of $m=-7/2$. That one measured lifetime does not bound the complete qudit relaxation matrix or pure dephasing.', ['Lifetime of $m=-7/2$ (s)', 'Added infidelity'], rows, 'rr', label='tab:relaxation')
macro('FlipMax', sci(jf['max'], 1)); macro('FlipMean', sci(jf['mean'], 1)); macro('FlipTransverseMax', sci(jf['transverse_only_max'], 1))
k01 = km[np.isclose(km.electron_T1_us, .1)].iloc[0]
macro('FlipsPerGate', f'{k01.jumps_per_gate:.0f}'); macro('FlipPerGateMax', sci(math.ceil(k01.nuclear_flip_probability_per_gate_max * 1e4) / 1e4, 0))
macro('RelaxInfid', sci(float(rc[np.isclose(rc.edge_lifetime_us, 5.3e6)].added_infidelity.iloc[0]), 0)); macro('RelaxInfidCW', sci(float(rc[np.isclose(rc.edge_lifetime_us, 1e5)].added_infidelity.iloc[0]), 0))
key('nuclear_flip_probability_per_electron_flip_max', jf['max'], 'probability'); key('electron_flips_per_gate_100ns_0.4K', k01.jumps_per_gate, 'count'); key('relaxation_infidelity_T1_5.3s', float(rc[np.isclose(rc.edge_lifetime_us, 5.3e6)].added_infidelity.iloc[0]), 'infidelity')


# ====================================================================================
# MACROS OF THE EARLIER VERSION (unchanged definitions)
# ====================================================================================
ng = noise[np.isclose(noise.p_exc, pt) & np.isclose(noise.tau_c_us, .1)].iloc[0]
slow_n = noise[np.isclose(noise.p_exc, pt) & np.isclose(noise.tau_c_us, 1000)].iloc[0]
pol = noise[np.isclose(noise.p_exc, 1e-4, rtol=1e-10, atol=0) & np.isclose(noise.tau_c_us, .1)].iloc[0]


def trackedpct(mech, act, n=3):
    v = _load(R / f'validation_tracked_{mech}_B1.6_{act}.json')
    return pct(v['full_electron'][-1]['worst'], n) if v else PENDING


def scanmin(n, digits=1):
    sc = scans.get(n)
    return pct(min(z['worst'] for z in sc['scan']), digits) if sc else PENDING


def seqfull(n, digits=1):
    sc = scans.get(n)
    return pct(sc['sequences'][0]['full_worst'], digits) if sc and sc['sequences'] and sc['sequences'][0].get('full_worst') else PENDING


def transfer(n):
    sc = scans.get(n); tp = sc['sequences'][0].get('transfer_probability') if sc and sc['sequences'] else None
    return ' and '.join(f'{100 * x:.0f}\\%' for x in tp) if tp else PENDING


def comppct(n, key_, digits=2):
    v = comps.get(n)
    if not v:
        return PENDING
    val = {'held': v['held_out_min'], 'full': v['full_electron'][1]['worst'], 'scan': v['design_mesh_scan']['worst_point_L2']['worst'], 'two': seq_of(v, 0.)['full_worst'], 'three': seq_of(v, '0.73,2.38')['worst'],
           'seqmin': min([q.get('full_worst', q['worst']) for q in v['sequences']] + [q['worst'] for q in v['sequences']])}[key_]
    return pctfloor(val, digits)


def widepct(n, key_, digits=3):
    w = wides.get(n)
    if not w:
        return PENDING
    return pct({'scan': w['worst_point_L2']['worst'], 'audit': w['audit_points'][1]['worst']}[key_], digits)


def resolved_min(key_, digits=2):
    vals = []
    for n in ('composable_N_B1.6_dual', 'composable_N_B1.6_single', 'composable_N_B1.03_dual', 'composable_N_B1.714_dual'):
        v = comps.get(n)
        if not v:
            return PENDING
        if key_ == 'held':
            vals += [v['held_out_min'], v['design_mesh_scan']['worst_point_L2']['worst'], v['full_electron'][1]['worst']]
        else:
            vals += [q.get('full_worst', q['worst']) for q in v['sequences']] + [q['worst'] for q in v['sequences']]
    return pctfloor(min(vals), digits)


def trk(n, what):
    r_ = trk_rob.get(n)
    if not r_:
        return PENDING
    if what == 'gain':
        gm = {g['gain']: g['worst'] for g in r_['gain']}
        return f'{100 * gm[0.97]:.1f}\\% and {100 * gm[1.03]:.1f}\\%'
    if what == 'gainmin':
        gm = {g['gain']: g['worst'] for g in r_['gain']}
        return pct(min(gm[0.97], gm[1.03]), 1)
    if what == 'corner':
        return pct(r_['worst_corner']['worst'], 1)
    if what == 'cornerfull':
        return pct(r_['worst_corner_full']['worst'], 1) if r_.get('worst_corner_full') else PENDING


robust_eps = 1 - robv['robust_N_B1.6_dual_refined']['selected_corner_physical']['worst']
pe_robust = maximum_excited_fraction(48., .1, total_error=.01, coherent_error=float(robust_eps))
OLD = {'SingleNPercent': pct(nom.loc['nominal_nuclear_B1.6_single'].full, 4), 'PlainSinglePercent': pct(nom.loc['nominal_nuclear_B1.6_single'].plain, 4),
       'StartMinThirtyFivePercent': scanmin('nominal_N_B1.35_dual', 0), 'StartSeqThirtyFivePercent': seqfull('nominal_N_B1.35_dual', 0), 'StartTransferThirtyFive': transfer('nominal_N_B1.35_dual'),
       'StartMinSixteenPercent': scanmin('nominal_N_B1.6_dual', 3), 'StartMinSinglePercent': scanmin('nominal_nuclear_B1.6_single', 3), 'StartMinTrackedPercent': scanmin('tracked_electron_B1.6_single', 3),
       'CompSixteenHeldPercent': comppct('composable_N_B1.6_dual', 'held', 3), 'CompSixteenFullPercent': comppct('composable_N_B1.6_dual', 'full', 3), 'CompSeventeenHeldPercent': comppct('composable_N_B1.714_dual', 'held', 3),
       'CompOneThreeHeldPercent': comppct('composable_N_B1.03_dual', 'held', 3), 'CompSingleHeldPercent': comppct('composable_N_B1.6_single', 'held', 3), 'CompThirtyFiveHeldPercent': comppct('composable_N_B1.35_dual', 'held', 1),
       'CompSixteenScanPercent': comppct('composable_N_B1.6_dual', 'scan', 3), 'CompSixteenTwoPercent': comppct('composable_N_B1.6_dual', 'two', 3), 'CompSixteenThreePercent': comppct('composable_N_B1.6_dual', 'three', 3),
       'CompThirtyFiveThreePercent': comppct('composable_N_B1.35_dual', 'three', 1), 'CompResolvedHeldMinPercent': resolved_min('held', 1), 'CompResolvedSeqMinPercent': resolved_min('seq', 1),
       'CompSixteenSeqMinPercent': comppct('composable_N_B1.6_dual', 'seqmin', 1), 'NominalSixteenWidePercent': widepct('nominal_N_B1.6_dual', 'scan', 2), 'WindowSixteenHeldPercent': windows['window_N_B1.6_dual'] and pct(windows['window_N_B1.6_dual']['held_out_min'], 3),
       'WindowSixteenAuditPercent': widepct('window_N_B1.6_dual', 'audit', 2), 'WindowSixteenWidePercent': widepct('window_N_B1.6_dual', 'scan', 2),
       'TrackedGainSinglePercent': trk('tracked_electron_B1.6_single', 'gain'), 'TrackedGainDualPercent': trk('tracked_electron_B1.6_dual', 'gain'), 'TrackedCornerSinglePercent': trk('tracked_electron_B1.6_single', 'corner'),
       'TrackedCornerSingleFullPercent': trk('tracked_electron_B1.6_single', 'cornerfull'), 'PeRequirementRobust': f'{pe_robust:.1e}'.replace('e-0', '\\times10^{-').replace('e-', '\\times10^{-') + '}',
       'ThermalNoiseF': f'{ng.fidelity:.3f}', 'SlowNoiseF': f'{slow_n.fidelity:.5f}', 'PolarizedNoiseF': f'{pol.fidelity:.4f}',
       'TrackedElectronSinglePercent': trackedpct('electron', 'single'), 'TrackedElectronDualPercent': trackedpct('electron', 'dual'), 'TrackedMagneticSinglePercent': trackedpct('magnetic', 'single'), 'TrackedMagneticDualPercent': trackedpct('magnetic', 'dual'),
       'SlopeExact': f'{slope_exact:.1f}', 'SlopeAnalytic': f'{slope_analytic:.1f}', 'PeRequirement': f'{pe_req:.2e}'}
MACROS.update(OLD)

# ====================================================================================
# NEW MACROS FOR THE REVISED TEXT
# ====================================================================================
dual = [nom.loc[n].full for n, _ in NOMINAL_CASES[:4]]
macro('NomDualMinPercent', pct(min(dual), 3)); macro('NomDualMaxPercent', pct(max(dual), 3))
for n, name in (('nominal_N_B1.03_dual', 'NomDualOneZeroThreePercent'), ('nominal_N_B1.35_dual', 'NomDualOneThreeFivePercent'), ('nominal_N_B1.6_dual', 'NomDualOneSixPercent'), ('nominal_N_B1.714_dual', 'NomDualOneSevenOneFourPercent')):
    macro(name, pct(nom.loc[n].full, 3))
plain3 = [nom.loc[n].plain for n in ('nominal_N_B1.03_dual', 'nominal_N_B1.6_dual', 'nominal_N_B1.714_dual')]
macro('PlainMinPercent', pct(min(plain3), 1)); macro('PlainMaxPercent', pct(max(plain3), 1)); macro('PlainThirtyFivePercent', f'{100 * nom.loc["nominal_N_B1.35_dual"].plain:.0f}\\%')
macro('PeakToneMin', f'{nom.peak_tone_kHz.min():.0f}'); macro('PeakToneMax', f'{nom.peak_tone_kHz.max():.0f}'); macro('HalfbandMax', f'{nom.halfband_MHz.max():.2f}')
e7 = op[(op.mechanism == 'electron') & (op.tones == 7)].iloc[0]; e14 = op[(op.mechanism == 'electron') & (op.tones == 14)].iloc[0]
m7 = op[(op.mechanism == 'magnetic') & (op.tones == 7)].iloc[0]; m14 = op[(op.mechanism == 'magnetic') & (op.tones == 14)].iloc[0]
macro('LinElectronSingleOwn', pct(e7.linear_projected, 4)); macro('LinElectronSingleFull', f'{100 * e7.linear_full:.0f}\\%'); macro('LinElectronDualFull', f'{100 * e14.linear_full:.0f}\\%')
macro('LinMagneticSingleFull', f'{100 * m7.linear_full:.0f}\\%'); macro('LinMagneticDualFull', f'{100 * m14.linear_full:.0f}\\%')
macro('ShiftMin', f'{op.tracked_shift_kHz.min():.0f}'); macro('ShiftMax', f'{op.tracked_shift_kHz.max():.0f}')
macro('RmsRabiMin', f'{np.sqrt(op.tracked_u2.min()) * OMEGA_PER_U:.0f}'); macro('RmsRabiMax', f'{np.sqrt(op.tracked_u2.max()) * OMEGA_PER_U:.0f}')
vn = robv['nominal_N_B1.6_dual']; vr = robv['robust_N_B1.6_dual_refined']; vs = robv['robust_N_B1.6_single_seed1']
macro('NomCornerLoss', f'{100 * (1 - vn["selected_corner_physical"]["worst"]):.1f}\\%'); macro('RobCornerPercent', pct(vr['selected_corner_physical']['worst'], 2)); macro('RobHeldPercent', pct(vr['heldout_rwa_min'], 2))
macro('RobNominalPercent', pct(vr['nominal_physical']['worst'], 2)); macro('RobSingleCornerPercent', pct(vs['selected_corner_physical']['worst'], 1))
macro('TrackedGainSingleMinPercent', trk('tracked_electron_B1.6_single', 'gainmin'))
release = json.loads((ROOT / 'release_metadata.json').read_text())
def doi_url(value):
    return '' if not value else (value if value.startswith('https://doi.org/') else 'https://doi.org/' + value)
macro('DataDOI', doi_url(release.get('data_doi'))); macro('CodeDOI', doi_url(release.get('code_doi'))); macro('CodeURL', release.get('repository_url') or '')


# ====================================================================================
# TABLE 1 OF THE MAIN TEXT: summary of the calculated fidelities
# ====================================================================================
def F(x, n=3):
    return PENDING if x is None else pct(x, n)


cv16 = comps['composable_N_B1.6_dual']; cv7 = comps['composable_N_B1.6_single']; cv35 = comps['composable_N_B1.35_dual']
tipn = (lambda name: (lambda z: None if z is None or not len(z) else float(z.mean_infidelity.iloc[0]))(None if tnz is None else tnz[(tnz.pulse == name) & np.isclose(tnz.sigma_mT, 2.)]))
gm7 = {g['gain']: g['worst'] for g in trk_rob['tracked_electron_B1.6_single']['gain']}
SEC = lambda t: r'\multicolumn{5}{l}{\textit{' + t + r'}} \\'
T1 = [SEC('Ideal model: static electron, exact calibration, one start time, direct drive'),
      ['Unshaped pulse, constant amplitudes', '14', '12', pct(nom.loc['nominal_N_B1.6_dual'].plain, 1), 'L2'],
      ['Optimized pulse, prepared electron', '7', '12', pct(nom.loc['nominal_nuclear_B1.6_single'].full, 4), 'L4'],
      [r'Optimized pulse, unknown electron state$^{\rm a}$', '14', '12', pct(min(dual), 3) + '--' + pct(max(dual), 3), 'L4'],
      ['Best pulse with one tone left out', '6', '12', MACROS['SixToneBestPercent'], 'L2'],
      [r'Hyperfine-modulation drive $S_zI_x$', '7 / 14', '12', MACROS['HfSinglePercent'] + ' / ' + MACROS['HfDualPercent'], 'L4'],
      ['Published central parameter values', '7 / 14', '12', MACROS['PubSinglePercent'] + ' / ' + MACROS['PubDualPercent'], 'L4'],
      SEC('Reuse at start times within 100 ms'),
      ['Pulse designed for one start time, worst of 400', '14', '12', pct(wides['nominal_N_B1.6_dual']['worst_point_L2']['worst'], 2), 'L2'],
      ['Composable pulse, worst of 48 other start times', '14 / 7', '12', pctfloor(cv16['held_out_min'], 3) + ' / ' + pctfloor(cv7['held_out_min'], 3), 'L2'],
      ['Composable pulse, two / three in a row', '14', '24 / 39', pctfloor(seq_of(cv16, 0.)['full_worst'], 3) + ' / ' + pctfloor(seq_of(cv16, '0.73,2.38')['worst'], 3), 'L4 / L2'],
      [r'Same at $1.35$~T: one start time$^{\rm b}$ / composable', '14', '12', scanmin('nominal_N_B1.35_dual', 0) + ' / ' + pctfloor(cv35['held_out_min'], 1), 'L2'],
      SEC('Drive through the electron (electron-mediated / magnetic)'),
      ['Comb shift ignored', '7', '12', f'{100 * e7.linear_full:.0f}\\% / {100 * m7.linear_full:.0f}\\%', 'L4'],
      ['Comb shift tracked', '7', '12', pct(e7.tracked_full, 3) + ' / ' + pct(m7.tracked_full, 3), 'L4'],
      ['Comb shift tracked', '14', '12', pct(e14.tracked_full, 3) + ' / ' + pct(m14.tracked_full, 3), 'L4'],
      ['Slower gate: shift ignored / tones moved / tracked', '7', MACROS['SlowT'], ' / '.join(MACROS[k] for k in ('SlowLinearPercent', 'SlowMovedPercent', 'SlowTrackedPercent')), 'L4'],
      SEC(r'Calibration errors (direct drive unless stated)'),
      [r'Worst corner of equation~(\ref{eq:box}), pulse designed without errors', '14', '12', pct(vn['selected_corner_physical']['worst'], 1), 'L2'],
      [r'Worst corner of equation~(\ref{eq:box}), robust pulse', '14 / 7', '48', pct(vr['selected_corner_physical']['worst'], 2) + ' / ' + pct(vs['selected_corner_physical']['worst'], 1), 'L2'],
      [r'Worst corner of equation~(\ref{eq:box}), tracked electron-mediated pulse', '7', '12', pct(trk_rob['tracked_electron_B1.6_single']['worst_corner_full']['worst'], 1), 'L4'],
      [r'Tip-field noise of $2$~mT r.m.s., average', '7 / 14', '12', (F(1 - tipn('nominal_nuclear_B1.6_single'), 2) if tnz is not None else PENDING) + ' / ' + (F(1 - tipn('nominal_N_B1.6_dual'), 2) if tnz is not None else PENDING), 'L2'],
      [r'Tip-field noise of $2$~mT r.m.s., robust pulse', '14', '48', F(1 - tipn('robust_N_B1.6_dual_refined'), 2) if tnz is not None else PENDING, 'L2'],
      [r'Amplitude error of $1\%$ / $3\%$, pulse designed without errors', '14', '12', (pct(1 - cal_at('nominal_N_B1.6_dual', 'gain', 1.), 2) + ' / ' + pct(1 - cal_at('nominal_N_B1.6_dual', 'gain', 3.), 1)) if (cs and cal is not None) else PENDING, 'L2'],
      [r'Tone phases unknown by $10^\circ$ r.m.s.: fixed reference / reference of the tones', '14', '12', (pct(1 - ph[10.]['raw_mean'], 0) + ' / ' + pct(1 - ph[10.]['calibrated_mean'], 3)) if tf else PENDING, 'L2'],
      SEC('Electron switching and relaxation (prepared electron, direct drive)'),
      [r'$\tau_c=0.1\,\mu$s, $p_e=0.17$ (reported conditions, $0.4$~K)', '7', '12', f'{100 * ng.fidelity:.1f}\\%', 'L1'],
      [r'$\tau_c=0.1\,\mu$s, $p_e=10^{-4}$', '7', '12', pct(pol.fidelity, 2), 'L1'],
      [r'$\tau_c=1$~ms, $p_e=0.17$', '7', '12', pct(slow_n.fidelity, 2), 'L1'],
      [r'Illustrative ladder relaxation, edge lifetime $5.3$~s', '7', '12', pct(float(rc[np.isclose(rc.edge_lifetime_us, 5.3e6)].fidelity.iloc[0]), 4), 'L1']]
table('table_fidelities', r'\textbf{Calculated fidelities of the eight-level rotation $G$ for \Ti{} at $1.6$~T.} Every value holds for the conditions of its row only; the rows are not combined into one device fidelity. Levels of validation: L1, rotating-wave model on the design grid; L2, real waveform in '
      r'the eight nuclear levels; L4, complete 16-level model with leakage counted as error (Methods).', ['Condition', 'Tones', r'$T$ ($\mu$s)', 'Fidelity', 'Level'], T1, align=r'L{.46\textwidth}llll', label='tab:fidelities', size=r'\footnotesize', colsep='3pt', folder=MG, placement='p',
      notes=r'$^{\rm a}$At $1.03$, $1.35$, $1.6$ and $1.714$~T. $^{\rm b}$Worst of 24 start times within $10\,\mu$s.')

# ------------------------------------------------------------------ separately archived v5.3.1 recalculations
revision = _load(R / 'revision_selected_validation.json')
if revision:
    rows = [[f'{z["B_T"]:g}', str(z['tones']), f'{z["T_us"]:g}',
             pct(z['original_scan_L2_fidelity'], 5), pct(z['physical_projected']['worst'], 5),
             pct(z['full_electron'][-1]['worst'], 5), infid(abs(z['full_step_fidelity_difference']))]
            for z in revision['cases']]
    table('selected_validation_table',
          r'Independent recalculations of selected tone-number and duration results. '
          r'The original v5.3.0 sweeps retained scalar results but not their fitted coefficients. '
          r'These separate v5.3.1 calculations use the original settings and two initializations (seeds '
          r'0 and 1), selecting by the L1 design fidelity; both candidates and the selected '
          r'coefficients are archived. Original scan values remain unchanged. '
          r'L4 uses the complete 16-level model at 50-ps steps; the last column is the absolute '
          r'fidelity change on refining 100-ps steps to 50 ps. The six-tone case omits the outer '
          r'link with index 6. These checks do not certify global optimality or upgrade '
          r'every original sweep point to L4.',
          ['$B$ (T)', 'Tones', r'$T$ ($\mu$s)', 'Original L2', 'Repeated L2', 'Repeated L4', r'$|\Delta F|$'],
          rows, 'rrrrrrr', label='tab:revision_validation', size=r'\footnotesize', colsep='3pt')

# ------------------------------------------------------------------ write macros and key results
(MG / 'numbers.tex').write_text('\n'.join('\\newcommand{\\' + k + '}{' + str(v) + '}' for k, v in MACROS.items()) + '\n')
for n in nom.index:
    key(f'full_model_fidelity_{n}', nom.loc[n].full)
key('robust_48us_worst_corner_L2', vr['selected_corner_physical']['worst']); key('electron_switching_thermal_0.1us', ng.fidelity); key('electron_switching_pe1e-4_0.1us', pol.fidelity)
key('sufficient_excited_fraction_12us', pe_req, 'probability'); key('comb_shift_slope_exact_MHz_per_MHz2', slope_exact, 'MHz/MHz^2'); key('comb_shift_slope_formula_MHz_per_MHz2', slope_analytic, 'MHz/MHz^2')
for row in op.itertuples():
    key(f'tracked_full_{row.mechanism}_{row.tones}tones', row.tracked_full)
key('composable_14tones_1.6T_worst_of_48', cv16['held_out_min'])
pd.DataFrame(KEY).to_csv(R / 'key_results_summary.csv', index=False)
eb = error_budget(); eb.to_csv(R / 'error_budget.csv', index=False)
pend = [k for k, v in MACROS.items() if v == PENDING]
print(f'Wrote {len(MACROS)} macros ({len(pend)} pending: {", ".join(pend) if pend else "none"}), {len(list(SG.glob("*.tex")))} supplementary tables and Table 1.')
