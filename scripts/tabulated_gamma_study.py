"""Selected sensitivity check using Stone's tabulated 49Ti magnetic moment.

The retained nominal gamma is left unchanged in the historical studies. Here the
two 1.6-T direct-nuclear 12-us controls retain their exact raw envelope coefficients,
while the static Hamiltonian and resonant carrier frequencies use the tabulated
moment. No optimization or amplitude rescaling is performed. The new controls and
their complete parameters are archived separately and checked at L2 and L4.
"""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
import sys, json, time, hashlib
from pathlib import Path
from dataclasses import replace
from concurrent.futures import ProcessPoolExecutor
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'scripts'))
from qudit_control.model import MU_N
from qudit_control.io import load_pulse
from qudit_control.extended import ExtendedProblem, integrate_extended, full_lab_midpoint
from pulse_configuration_study import archive_control

MOMENT_ABS_MU_N = 1.10417
SPIN = 3.5
TABULATED_GAMMA = MU_N * MOMENT_ABS_MU_N / SPIN
PULSES = ('nominal_nuclear_B1.6_single', 'nominal_N_B1.6_dual')


def run_case(source):
    start = time.time()
    original, x, meta = load_pulse(ROOT, source)
    p = replace(original.p, gamma=TABULATED_GAMMA)
    pr = ExtendedProblem(B=original.B, p=p, T=original.T, amax=original.amax,
                         ncoef=original.ncoef, dt=original.dt, active=original.active,
                         carrier_branches=original.carrier_branches,
                         mechanism=original.mechanism, frame=original.frame)
    name = 'revision_tabulated_gamma_' + ('single' if len(pr.active) == 1 else 'dual')
    info = dict(operation='Retuned carriers with unchanged raw envelope coefficients',
                source_pulse=source, optimizer_run=False,
                source_coefficients_sha256=hashlib.sha256(
                    (ROOT / 'results/pulses' / f'{source}.npz').read_bytes()).hexdigest())
    archive_control(name, pr, x, info, meta['config'].get('seed', 0), 0,
                    'New v5.3.1 sensitivity calculation using the tabulated 49Ti moment; '
                    'same raw envelope coefficients, recomputed resonant carriers, no reoptimization.')
    with np.load(ROOT / 'results/pulses' / f'{name}.npz', allow_pickle=False) as saved:
        identical = np.array_equal(x, saved['x'])
    if not identical:
        raise RuntimeError('The retuned sensitivity control must preserve the original coefficients.')
    l2, _ = integrate_extended(pr, x, max_step=.004)
    l4 = [full_lab_midpoint(pr, x, dt=step) for step in (.0001, .00005)]
    rec = dict(name=name, source_pulse=source, gamma_nominal_MHz_per_T=original.p.gamma,
               gamma_tabulated_MHz_per_T=p.gamma, original_carriers_MHz=original.freq.tolist(),
               recalibrated_carriers_MHz=pr.freq.tolist(),
               carrier_changes_kHz=(1000 * (pr.freq - original.freq)).tolist(),
               coefficient_arrays_identical=bool(identical), amplitude_rescaled=False, optimizer_run=False,
               physical_projected=l2, full_electron=l4,
               full_step_fidelity_difference=l4[-1]['worst']-l4[-2]['worst'],
               elapsed_s=time.time()-start)
    (ROOT / 'results' / f'validation_{name}.json').write_text(json.dumps(rec, indent=2)+'\n')
    print(name, 'L2', l2['worst'], 'L4 (50 ps)', l4[-1]['worst'],
          'step change', rec['full_step_fidelity_difference'], flush=True)
    return rec


def main():
    started = time.time()
    with ProcessPoolExecutor(max_workers=2) as pool:
        rows = list(pool.map(run_case, PULSES))
    rec = dict(source='N. J. Stone, Atomic Data and Nuclear Data Tables 90, 75–176 (2005), Table 1, p. 88',
               source_doi='10.1016/j.adt.2005.04.001', magnetic_moment_mu_N=-MOMENT_ABS_MU_N,
               magnetic_moment_uncertainty_mu_N=.00001, spin=SPIN,
               nuclear_magneton_over_h_MHz_per_T=MU_N, gamma_tabulated_MHz_per_T=TABULATED_GAMMA,
               convention='Positive gamma magnitude, matching the sign convention of the retained Hamiltonian',
               scope='Two direct-nuclear 12-us nominal controls at 1.6 T; no reoptimization, no other studies replaced',
               cases=rows, elapsed_s=time.time()-started)
    (ROOT / 'results/revision_tabulated_gamma_check.json').write_text(json.dumps(rec, indent=2)+'\n')


if __name__ == '__main__':
    main()
