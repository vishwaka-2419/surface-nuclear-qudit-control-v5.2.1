"""A reproducible example of the conditions behind the tone-phase reference convention.

Two L2 pulses are composed at laboratory starts 0 and T. Static phases use the same
tone gains for both pulses; the comparison case redraws them for the second pulse.
This is a fixed illustrative draw, not a robustness bound or an ensemble estimate.
The raw target is G^2. The alternative target is D_s G^2 D_s^dagger, separately for
each constant electron branch. Population errors are evaluated for every diagonal
basis-state input; arbitrary coherent inputs relative to an external reference are
not covered by that reference convention.
"""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')
import sys, json
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
from qudit_control.io import load_pulse
from qudit_control.model import fidelity
from qudit_control.scenarios import projected_scenario, frame_from_tone_phases


def main():
    name = 'nominal_N_B1.6_dual'
    pr, x, _ = load_pulse(ROOT, name)
    rng = np.random.default_rng(20261202)
    first = np.deg2rad(10.) * rng.standard_normal(pr.J)
    second = np.deg2rad(10.) * rng.standard_normal(pr.J)
    frames = frame_from_tone_phases(pr, first)
    target = pr.G @ pr.G
    rows = []
    for label, phases in [('nominal', (np.zeros(pr.J), np.zeros(pr.J))),
                           ('static_phases', (first, first)),
                           ('phases_changed_between_pulses', (first, second))]:
        _, _, u0 = projected_scenario(pr, x, t0=0., tone_gain=np.exp(1j*phases[0]))
        _, _, u1 = projected_scenario(pr, x, t0=pr.T, tone_gain=np.exp(1j*phases[1]))
        sequence = np.asarray(u1) @ np.asarray(u0)
        branches = []
        for k, s in enumerate(pr.active):
            D = np.exp(1j*frames[s]) if label != 'nominal' else np.ones(pr.d)
            framed = D[:,None]*target*D.conj()[None,:]
            population_tv = .5*np.abs(np.abs(sequence[k])**2-np.abs(target)**2).sum(axis=0)
            branches.append(dict(branch=int(s), fixed_target_fidelity=float(fidelity(sequence[k], target)),
                                 first_pulse_tone_reference_fidelity=float(fidelity(sequence[k], framed)),
                                 maximum_basis_input_population_total_variation=float(population_tv.max())))
        rows.append(dict(case=label, branches=branches))
    report = dict(pulse=name, validation_level='L2', start_times_us=[0., pr.T], seed=20261202,
                  phase_standard_deviation_deg=10., first_phases_rad=first.tolist(), second_phases_rad=second.tolist(),
                  note='One specified draw. The alternative reference is branch dependent; no correction of an arbitrary fixed-reference target is asserted.',
                  results=rows)
    (ROOT/'results/revision_phase_sequence_check.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
