"""Nuclear transitions caused by electron scattering, and nuclear relaxation during a gate.

Tunnelling and substrate electrons couple to the electron spin S of the atom, not to
the nucleus.  Because the hyperfine interaction admixes |s, m> with |s', m -/+ 1>
(amplitude ~ A_t/2 nu_e), a scattering event that acts on S has a small probability of
changing the nuclear label m.  This module quantifies that probability from the exact
16 eigenstates, builds a Korringa-type rate model normalised to an electron lifetime,
and propagates a driven nuclear gate under a population-relaxation channel.

Rates are in 1/microsecond, frequencies in MHz, temperatures in kelvin.
"""
import numpy as np
from scipy.linalg import expm
from .model import branches, hamiltonian, spin
from .requirements import K_PER_MHZ


def eigen_spin_operators(B, p):
    """Electron spin operators S_x, S_y, S_z in the adiabatic eigenbasis.

    Basis order: lower electron state with m = +I..-I, then upper electron state with
    m = +I..-I.  Returns (energies in MHz, [Sx, Sy, Sz]) with the branch energies on
    the absolute scale of the static Hamiltonian.
    """
    H, S, _ = hamiltonian(B, p)
    _, _, V, _ = branches(B, p)
    Vj = np.concatenate(V, axis=1)
    E = np.real(np.diag(Vj.conj().T @ H @ Vj))
    return E, [Vj.conj().T @ s @ Vj for s in S]


def scattering_weights(B, p, components=('x', 'y', 'z')):
    """Matrix-element weights w[f, i] = sum_alpha |<f|S_alpha|i>|^2 of electron scattering."""
    _, S = eigen_spin_operators(B, p)
    idx = dict(x=0, y=1, z=2)
    return sum(np.abs(S[idx[c]]) ** 2 for c in components)


def jump_flip_probability(B, p, components=('x', 'y', 'z')):
    """Probability that an electron-state change also changes the nuclear label.

    For each initial state |s, m> the electron-changing transitions go to the other
    branch; the returned array (2, d) gives the fraction of their weight that ends in
    m' != m.  ``intra`` is the weight of nuclear-changing transitions that do not change
    the electron state, relative to the electron-changing weight.
    """
    w = scattering_weights(B, p, components)
    d = int(2 * p.I + 1)
    flip = np.zeros((2, d))
    intra = np.zeros((2, d))
    for s in (0, 1):
        o = 1 - s
        for m in range(d):
            i = s * d + m
            cross = w[o * d:(o + 1) * d, i]
            same = w[s * d:(s + 1) * d, i].copy()
            same[m] = 0.
            flip[s, m] = 1 - cross[m] / cross.sum()
            intra[s, m] = same.sum() / cross.sum()
    return flip, intra


def leading_order_flip_probability(B, p):
    """Leading-order estimate (A_t/2 nu_e)^2 [I(I+1) - m(m -/+ 1)] x 2 for isotropic scattering.

    The factor 2 is the ratio of the longitudinal weight |<e,m-/+1|S_z|g,m>|^2 = eps^2 to the
    electron-flip weight |<e,m|S_x|g,m>|^2 + |<e,m|S_y|g,m>|^2 = 1/2.  The exact 16-level
    values differ from this estimate by up to about 30% for individual levels, because the
    transverse tip field rotates the nuclear axes of the two branches slightly differently.
    """
    from .requirements import electron_splitting
    nu = electron_splitting(B, p)
    I = p.I
    m = np.arange(I, -I - 1, -1.)
    eps2 = (p.A_t / (2 * nu)) ** 2
    lower = 2 * eps2 * (I * (I + 1) - m * (m - 1))      # |g,m> -> |e,m-1>
    upper = 2 * eps2 * (I * (I + 1) - m * (m + 1))      # |e,m> -> |g,m+1>
    return np.array([lower, upper])


def bath_factor(omega, temperature):
    """Spectral factor omega/(1-exp(-h omega/kT)) of scattering off a Fermi sea at zero bias (MHz).

    ``omega`` is the energy released by the atom (MHz); the limit omega -> 0 is kT/h.
    """
    kT = temperature / K_PER_MHZ
    x = np.asarray(omega, float) / kT
    small = np.abs(x) < 1e-9
    xs = np.where(small, 1., x)
    return np.where(small, kT, xs * kT / (-np.expm1(-xs)))


def korringa_rates(B, p, temperature=0.4, electron_T1=0.1, components=('x', 'y', 'z')):
    """Golden-rule rate matrix W[f, i] (1/us) for exchange scattering by a thermal electron bath.

    The overall strength is fixed by the electron relaxation time ``electron_T1`` (us) of the
    bare two-level electron, 1/T1 = (c/2) nu_e coth(h nu_e/2kT).  This is a minimal model
    of scattering by substrate electrons at zero bias; a spin-polarised tunnel current adds
    bias-dependent terms that are not included.
    """
    from .requirements import electron_splitting
    E, _ = eigen_spin_operators(B, p)
    w = scattering_weights(B, p, components)
    nu = electron_splitting(B, p)
    c = 2 / (electron_T1 * (bath_factor(nu, temperature) + bath_factor(-nu, temperature)))
    omega = E[None, :] - E[:, None]            # energy released going i -> f
    W = c * w * bath_factor(omega, temperature)
    np.fill_diagonal(W, 0.)
    return W


def nuclear_lifetimes(B, p, temperature=0.4, electron_T1=0.1, components=('x', 'y', 'z')):
    """Lifetime (us) of each nuclear label m under the Korringa model, electron thermally averaged.

    Returns a dictionary with the rate out of label m for the lower and upper electron
    state, the thermal average, the corresponding lifetimes, and the electron jump rate.
    """
    from .requirements import thermal_population
    W = korringa_rates(B, p, temperature, electron_T1, components)
    d = int(2 * p.I + 1)
    out = np.zeros((2, d))
    for s in (0, 1):
        for m in range(d):
            i = s * d + m
            keep = [m, d + m]
            out[s, m] = W[:, i].sum() - W[keep, i].sum()
    pe = thermal_population(B, p, temperature)
    avg = (1 - pe) * out[0] + pe * out[1]
    k_up = np.array([W[d + m, m] for m in range(d)])
    k_down = np.array([W[m, d + m] for m in range(d)])
    jump_rate = (1 - pe) * k_up.mean() + pe * k_down.mean()
    return dict(rate_lower=out[0], rate_upper=out[1], rate_thermal=avg, lifetime_thermal_us=1 / avg,
                thermal_excited_fraction=pe, electron_jump_rate_per_us=float(jump_rate),
                k_up_per_us=float(k_up.mean()), k_down_per_us=float(k_down.mean()))


def ladder_rates(I, edge_lifetime, edge=-1):
    """Adjacent-level rate matrix R[f, i] (1/us) with flip-flop matrix elements.

    Rates between m and m +/- 1 are proportional to I(I+1) - m(m +/- 1) in both
    directions (infinite nuclear temperature), scaled so that the edge level
    (m = -I for ``edge=-1``, m = +I for ``edge=0``) has the given lifetime.
    """
    d = int(2 * I + 1)
    m = np.arange(I, -I - 1, -1.)
    R = np.zeros((d, d))
    for k in range(d - 1):
        el = I * (I + 1) - m[k] * (m[k] - 1)          # between m_k and m_k - 1 = m_{k+1}
        R[k + 1, k] = el
        R[k, k + 1] = el
    out_edge = R[:, edge].sum()
    return R / (out_edge * edge_lifetime)


def relaxation_channel(pr, x, R, dt=.0125):
    """Average gate fidelity of a driven single-branch pulse with population transfer rates R[f, i].

    Lindblad operators sqrt(R_fi)|f><i| (invariant under the diagonal interaction-picture
    transformation).  Strang splitting: half unitary step, exact dissipative step, half
    unitary step, applied to all d^2 matrix units.
    """
    from .extended import ExtendedProblem
    if len(pr.active) != 1:
        raise ValueError('relaxation_channel expects a single active branch')
    problem = ExtendedProblem(B=pr.B, p=pr.p, T=pr.T, amax=pr.amax, ncoef=pr.ncoef, dt=dt, kind=pr.kind,
                              active=pr.active, carrier_branches=pr.carrier_branches, mechanism=pr.mechanism)
    H = problem.hamiltonians(x)[0]
    w, v = np.linalg.eigh(H)
    half = (v * np.exp(-1j * np.pi * problem.dt * w)[:, None, :]) @ v.conj().swapaxes(-1, -2)
    d = pr.d
    R = np.asarray(R, float)
    gamma = R.sum(axis=0)                                # total rate out of each level
    M = R - np.diag(gamma)
    pop = expm(M * problem.dt)
    damp = np.exp(-.5 * problem.dt * (gamma[:, None] + gamma[None, :]))
    idx = np.arange(d)
    inputs = np.eye(d * d, dtype=complex).reshape(d * d, d, d)
    out = inputs.copy()
    for u in half:
        out = u @ out @ u.conj().T
        diag = out[:, idx, idx]
        out = out * damp
        out[:, idx, idx] = diag @ pop.T
        out = u @ out @ u.conj().T
    G = pr.target_at(pr.active[0]) if hasattr(pr, 'target_at') else pr.G
    ideal = G @ inputs @ G.conj().T
    overlap = float(np.einsum('aij,aij->', ideal.conj(), out).real)
    trace = float(np.real(np.einsum('aii->', out[[k * d + k for k in range(d)]])))
    return dict(fidelity=(d + overlap) / (d * (d + 1)), trace_preservation=trace / d, dt_us=problem.dt,
                mean_out_rate_per_us=float(gamma.mean()))
