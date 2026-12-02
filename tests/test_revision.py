"""Tests of the v5.3 additions: tip-field sensitivity, frozen-pulse scenarios, tone subsets,
the hyperfine-modulation drive, electron-scattering-induced nuclear transitions and relaxation."""
from dataclasses import replace
import numpy as np
import pytest
from scipy.linalg import expm
from qudit_control.model import Parameters, hamiltonian, branches, spin, fidelity, target
from qudit_control.extended import (ExtendedProblem, nominal_parameters, projected, full_operator,
                                    integrate_extended, full_lab_midpoint, plain_envelope)
from qudit_control import sensitivity as sens
from qudit_control import scenarios as scen
from qudit_control import relaxation as rel
from qudit_control.decompose import block_bound, givens_decomposition
from qudit_control.requirements import electron_splitting, thermal_population


def test_tip_nuclear_default_is_inert_and_dipolar_limit_shifts_zeeman():
    p = nominal_parameters()
    H0, _, _ = hamiltonian(1.6, p)
    H1, _, _ = hamiltonian(1.6, replace(p, tip_nuclear=0.))
    assert np.array_equal(H0, H1)
    # a fully dipolar tip field along z adds gamma*B_tip to the nuclear Zeeman term
    q = replace(p, tip_angle=0., A_t=0.)
    f0 = sens.transition_frequencies(1.6, q)
    f1 = sens.transition_frequencies(1.6, replace(q, tip_nuclear=1.))
    assert np.allclose(f1[1] - f0[1], +q.gamma * q.B_tip, atol=1e-9)     # upper state: rises with field
    assert np.allclose(f1[0] - f0[0], -q.gamma * q.B_tip, atol=1e-9)     # lower state: falls with field


def test_field_and_hyperfine_sensitivities_have_the_expected_signs():
    p = nominal_parameters()
    sB = sens.frequency_sensitivity(1.6, p, 'B')
    sA = sens.frequency_sensitivity(1.6, p, 'A_z')
    # +/- gamma_N up to the second-order hyperfine correction (below 1%)
    assert np.allclose(sB[1], +p.gamma, rtol=8e-3) and np.allclose(sB[0], -p.gamma, rtol=8e-3)
    assert np.allclose(sA, 0.5, rtol=2e-3)                               # both combs move together


def test_tip_field_tilt_formula_matches_exact_sensitivity():
    p = nominal_parameters()
    a = sens.analytic_tip_sensitivity(1.6, p)
    exact_Bt = sens.frequency_sensitivity(1.6, p, 'B_tip')
    exact_phi = sens.frequency_sensitivity(1.6, p, 'tip_angle')
    assert a['tilt_deg'] == pytest.approx(0.606, abs=0.01)
    # the leading-order tilt formula gives the comb mean of the 16-level result to 1%; individual
    # lines deviate by up to ~13% through the nu_e dependence of the second-order hyperfine shift
    assert exact_Bt.mean() == pytest.approx(a['dnu_dBtip_MHz_per_T'], rel=0.01)
    assert exact_phi.mean() == pytest.approx(a['dnu_dangle_MHz_per_deg'], rel=0.01)
    assert np.allclose(exact_Bt, a['dnu_dBtip_MHz_per_T'], rtol=0.15)
    assert np.allclose(exact_phi, a['dnu_dangle_MHz_per_deg'], rtol=0.08)
    # the shift is quadratic in the transverse tip field: no first-order sensitivity at phi = 0
    q = replace(p, tip_angle=0.)
    assert np.max(np.abs(sens.frequency_sensitivity(1.6, q, 'tip_angle'))) < 2e-6
    assert np.max(np.abs(sens.frequency_sensitivity(1.6, q, 'B_tip'))) < 1e-2    # MHz/T: only via nu_e


def test_detuning_coefficient_matches_direct_calculation():
    ix, iy, iz = spin(3.5)
    G = expm(-.5j * np.pi * iy)
    T = 12.
    a = .25 / T
    for delta in (2e-4, 5e-4):
        U = expm(-2j * np.pi * T * (a * iy + delta * iz))
        assert 1 - fidelity(U, G) == pytest.approx(sens.detuning_infidelity_coefficient() * (delta * T) ** 2, rel=0.03)


def test_hyperfine_modulation_operator_is_a_branch_signed_nuclear_drive():
    p = nominal_parameters()
    _, DN, _, _ = projected(1.6, p, 'nuclear')
    _, DA, _, _ = projected(1.6, p, 'hyperfine')
    off = ~np.eye(8, dtype=bool)
    assert np.allclose(DA[0][off], -DN[0][off], atol=2e-3)
    assert np.allclose(DA[1][off], +DN[1][off], atol=2e-3)
    with pytest.raises(ValueError):
        full_operator(p, 'unknown')


def test_tone_subset_problem_and_gradient():
    full = ExtendedProblem(T=2., ncoef=8, dt=.025, active=(0,))
    sub = ExtendedProblem(T=2., ncoef=8, dt=.025, active=(0,), tones=(0, 2, 5))
    assert sub.J == 3 and np.allclose(sub.freq, full.freq[[0, 2, 5]])
    x = sub.initial(seed=3)
    assert x.size == sub.K * 3 * 2
    val, g = sub.objective(x)
    for k in (0, 7, 19):
        xp = x.copy(); xm = x.copy(); xp[k] += 1e-5; xm[k] -= 1e-5
        fd = (sub.objective(xp)[0] - sub.objective(xm)[0]) / 2e-5
        assert np.isclose(fd, g[k], atol=2e-8, rtol=2e-4)
    long = ExtendedProblem(T=12., ncoef=8, dt=.05, active=(0,), tones=(0, 2, 5))
    assert plain_envelope(long)(0.).shape == (3,)
    with pytest.raises(ValueError):
        ExtendedProblem(T=2., ncoef=8, dt=.025, active=(0,), tones=(0, 0))
    with pytest.raises(ValueError):
        ExtendedProblem(T=2., ncoef=8, dt=.025, active=(0,), tones=(0,), carrier_offset=np.zeros(7))


def test_scenarios_reduce_to_the_nominal_propagators():
    pr = ExtendedProblem(T=.5, ncoef=8, dt=.0125, active=(0, 1))
    x = pr.initial(seed=1)
    a, _ = integrate_extended(pr, x, max_step=.004)
    b, fs, U = scen.projected_scenario(pr, x)
    c, _, _ = scen.projected_scenario(pr, x, tone_gain=np.ones(pr.J))
    assert abs(a['worst'] - b) < 1e-12 and abs(b - c) < 1e-12
    f = full_lab_midpoint(pr, x, dt=.0002)
    g, gs, leak = scen.full_scenario(pr, x, dt=.0002)
    assert abs(f['worst'] - g) < 1e-10 and max(leak) < 1e-3
    with pytest.raises(ValueError):
        scen.tone_gain_envelope(pr, x, np.ones(3))


def test_static_tone_phases_act_as_a_frame_change():
    # single branch, resonant-dominated pulse: tone phases are absorbed by D G D^dagger
    pr = ExtendedProblem(T=12., ncoef=8, dt=.0125, active=(0,))
    x = pr.initial()
    rng = np.random.default_rng(5)
    ph = rng.normal(0, .6, pr.J)
    raw, _, U = scen.projected_scenario(pr, x, tone_gain=np.exp(1j * ph))
    nominal, _, _ = scen.projected_scenario(pr, x)
    cal, _ = scen.calibrated_frame_fidelity(pr, U, ph)
    assert raw < 0.9                       # the uncorrected target is missed
    assert abs(cal - nominal) < 5e-3       # the frame change accounts for it


def test_jump_flip_probability_and_leading_order():
    p = nominal_parameters()
    flip, intra = rel.jump_flip_probability(1.6, p)
    lead = rel.leading_order_flip_probability(1.6, p)
    assert flip.shape == (2, 8) and flip.max() < 1e-5 and flip.min() >= 0
    mask = lead > 1e-9
    # agreement within ~35%: the tip-field tilt adds a small interfering nuclear-axis rotation
    assert np.allclose(flip[mask], lead[mask], rtol=0.35)
    assert flip[0].mean() == pytest.approx(lead[0].mean(), rel=0.1)
    # without transverse hyperfine coupling and tip tilt an electron flip cannot change m
    q = replace(p, A_t=0., tip_angle=0.)
    f0, i0 = rel.jump_flip_probability(1.6, q)
    assert f0.max() < 1e-12 and i0.max() < 1e-12


def test_bath_factor_and_korringa_normalisation():
    assert rel.bath_factor(0., 0.4) == pytest.approx(0.4 / 4.799243073366221e-5)
    w = 5000.
    assert rel.bath_factor(-w, 0.4) / rel.bath_factor(w, 0.4) == pytest.approx(np.exp(-w * 4.799243073366221e-5 / 0.4))
    p = replace(nominal_parameters(), A_t=0., tip_angle=0.)
    W = rel.korringa_rates(1.6, p, temperature=0.4, electron_T1=0.1)
    d = 8
    up = np.array([W[d + m, m] for m in range(d)]); down = np.array([W[m, d + m] for m in range(d)])
    # 1/T1 of the bare electron, up to the m dependence of the splitting (A_z m, a few per cent)
    assert (up + down).mean() == pytest.approx(1 / 0.1, rel=5e-3)
    assert (up / (up + down)).mean() == pytest.approx(thermal_population(1.6, p, 0.4), rel=5e-3)
    life = rel.nuclear_lifetimes(1.6, nominal_parameters(), 0.4, 0.1)
    assert np.all(life['lifetime_thermal_us'] > 1e3)                      # nuclear lifetime >> electron lifetime


def test_ladder_rates_and_relaxation_channel_limits():
    R = rel.ladder_rates(3.5, edge_lifetime=5.3e6)
    assert R[:, -1].sum() == pytest.approx(1 / 5.3e6)
    assert np.allclose(R, R.T)
    pr = ExtendedProblem(T=2., ncoef=8, dt=.0125, active=(0,))
    x = pr.initial()
    U = pr.propagators(x)[0]
    free = rel.relaxation_channel(pr, x, np.zeros((8, 8)))
    assert free['fidelity'] == pytest.approx(float(fidelity(U, pr.W[0])), abs=1e-10)
    assert free['trace_preservation'] == pytest.approx(1., abs=1e-12)
    slow = rel.relaxation_channel(pr, x, rel.ladder_rates(3.5, 1e3))
    fast = rel.relaxation_channel(pr, x, rel.ladder_rates(3.5, 1e2))
    assert free['fidelity'] > slow['fidelity'] > fast['fidelity']
    assert slow['trace_preservation'] == pytest.approx(1., abs=1e-10)
    # short-time scaling: the loss is proportional to the rate
    assert (free['fidelity'] - fast['fidelity']) / (free['fidelity'] - slow['fidelity']) == pytest.approx(10., rel=0.05)
    with pytest.raises(ValueError):
        rel.relaxation_channel(ExtendedProblem(T=2., ncoef=8, dt=.0125, active=(0, 1)), x, R)


def test_block_bound_limits():
    G = target(3.5); d = len(G)
    assert block_bound(G, []) == pytest.approx(1.0, abs=1e-12)
    # no link driven: only diagonal unitaries are reachable
    diag = (d + np.abs(np.diag(G)).sum() ** 2) / (d * (d + 1))
    assert block_bound(G, range(d - 1)) == pytest.approx(diag, abs=1e-12)
    # leaving out an outer link costs less than leaving out an inner one, and the limit is symmetric
    outer, inner = block_bound(G, [0]), block_bound(G, [3])
    assert outer == pytest.approx(block_bound(G, [6]), abs=1e-12)
    assert .60 < outer < .68 and inner < outer
    # the bound is attained by the block-wise polar factors
    U = np.zeros_like(G)
    for a, b in ((0, 1), (1, d)):
        w, _, vh = np.linalg.svd(G[a:b, a:b]); U[a:b, a:b] = w @ vh
    assert fidelity(U, G) == pytest.approx(outer, abs=1e-12)


def test_givens_decomposition_reconstructs_the_target():
    G = target(3.5); d = len(G)
    steps, D = givens_decomposition(G)
    assert len(steps) == d * (d - 1) // 2
    assert np.max(np.abs(D - np.diag(np.diag(D)))) < 1e-10
    assert np.allclose(np.abs(np.diag(D)), 1.)
    assert all(0 <= k < d - 1 and 0 <= th <= np.pi + 1e-12 for k, th in steps)
