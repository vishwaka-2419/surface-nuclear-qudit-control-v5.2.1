"""Independent recalculation and frozen controls for selected revision claims.

The original v5.3.0 tone/duration scan arrays were not archived. This driver repeats
only four selected optimizations with their original settings and seeds, saves both
seed candidates and the selected waveform, and validates the selected waveform at
L2 and L4. It never overwrites the original scan records or calls its controls the
original ones. All finite-budget selection is made by the L1 design objective.
"""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
import sys, json, time, argparse, platform
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import scipy
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'scripts'))
from qudit_control.extended import ExtendedProblem, nominal_parameters, integrate_extended, full_lab_midpoint
from qudit_control.validation import resource_metrics
from pulse_configuration_study import archive_control

CASES = [
    dict(name='revision_duration_N_B1.6_single_T1.5', B=1.6, T=1.5, active=(0,), tones=None, maxiter=800),
    dict(name='revision_duration_N_B1.6_dual_T3', B=1.6, T=3., active=(0, 1), tones=None, maxiter=800),
    dict(name='revision_duration_N_B1.35_dual_T6', B=1.35, T=6., active=(0, 1), tones=None, maxiter=800),
    dict(name='revision_tones_N_B1.6_J6_missing6_T12', B=1.6, T=12., active=(0,), tones=(0, 1, 2, 3, 4, 5), maxiter=500),
]


def run_case(case):
    start = time.time()
    name = case['name']
    reference_results = Path(case.get('reference_results', ROOT / 'results'))
    record_path = ROOT / 'results' / f'validation_{name}.json'
    if record_path.exists():
        return json.loads(record_path.read_text())
    pr = ExtendedProblem(B=case['B'], p=nominal_parameters(), T=case['T'],
                         amax=.6/case['T'], ncoef=14, dt=min(.0125, case['T']/480),
                         active=case['active'], tones=case['tones'])
    best = None
    seeds = []
    provenance = ('Independent v5.3.1 recalculation using the original v5.3.0 settings; '
                  'the v5.3.0 scan waveform was not archived. Original scan results are retained unchanged.')
    for seed in (0, 1):
        opt, info = pr.optimize(maxiter=case['maxiter'], seed=seed)
        candidate = f'{name}_seed{seed}'
        archive_control(candidate, pr, opt.x, info, seed, case['maxiter'], provenance)
        seeds.append(dict(seed=seed, pulse=candidate, design_fidelity=info['worst_train'],
                          iterations=info['iterations'], optimizer_success=info['success'], message=info['message']))
        if best is None or info['worst_train'] > best[1]['worst_train']:
            best = (opt.x.copy(), info, seed)
        print(name, 'seed', seed, 'L1', info['worst_train'], 'seconds', round(time.time()-start, 2), flush=True)
    x, info, seed = best
    archive_control(name, pr, x, info, seed, case['maxiter'], provenance)
    l2, _ = integrate_extended(pr, x, max_step=min(.004, pr.T/3000))
    l4 = []
    for step in (.0001, .00005):
        v = full_lab_midpoint(pr, x, dt=step)
        l4.append(v)
        print(name, 'L4', step, v['worst'], flush=True)
    if case['tones'] is None:
        old = pd.read_csv(reference_results / 'gate_duration_study.csv')
        match = old[np.isclose(old.B_T, pr.B) & np.isclose(old.T_us, pr.T) & (old.tones == pr.J)].iloc[0]
        original_fidelity = float(match.L2_fidelity)
        original_source = 'gate_duration_study.csv'
    else:
        old = json.loads((reference_results / 'tone_number_study.json').read_text())
        match = next(r for r in old['subsets'] if r['tones'] == list(case['tones']))
        original_fidelity = match['L2_fidelity']
        original_source = 'tone_number_study.json'
    rec = dict(name=name, provenance=provenance, B_T=pr.B, T_us=pr.T, tones=pr.J,
               selected_seed=seed, seed_candidates=seeds,
               original_scan_source=original_source, original_scan_L2_fidelity=original_fidelity,
               design_fidelity=info['worst_train'], physical_projected=l2, full_electron=l4,
               L2_difference_from_original=l2['worst']-original_fidelity,
               full_step_fidelity_difference=l4[-1]['worst']-l4[-2]['worst'],
               resources=resource_metrics(pr, x), elapsed_s=time.time()-start)
    record_path.write_text(json.dumps(rec, indent=2))
    print('COMPLETE', name, 'L2', l2['worst'], 'original', original_fidelity, flush=True)
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=2)
    ap.add_argument('--reference-results', type=Path,
                    help='Original comparison results; defaults to results_archived if present, otherwise results.')
    args = ap.parse_args()
    reference_results = args.reference_results or (
        ROOT / 'results_archived' if (ROOT / 'results_archived').is_dir() else ROOT / 'results')
    for required in ('gate_duration_study.csv', 'tone_number_study.json'):
        if not (reference_results / required).is_file():
            ap.error(f'Original comparison file missing: {reference_results / required}')
    start = time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(run_case, [dict(case, reference_results=str(reference_results)) for case in CASES]))
    report = dict(version='5.3.1', status='independent recalculations, not recovered original controls',
                  environment=dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__),
                  seeds=[0, 1], selection='largest L1 design fidelity; no post-hoc L4 selection',
                  cases=rows, elapsed_s=time.time()-start)
    (ROOT/'results/revision_selected_validation.json').write_text(json.dumps(report, indent=2))
    pd.DataFrame([dict(pulse=r['name'], B_T=r['B_T'], T_us=r['T_us'], tones=r['tones'],
                       selected_seed=r['selected_seed'], original_L2=r['original_scan_L2_fidelity'],
                       repeated_L2=r['physical_projected']['worst'], repeated_L4=r['full_electron'][-1]['worst'],
                       step_difference=r['full_step_fidelity_difference']) for r in rows]).to_csv(
                           ROOT/'results/revision_selected_validation.csv', index=False)


if __name__ == '__main__':
    main()
