"""Frozen-pulse evaluation under perturbed Hamiltonians and line transfer functions.

A *frozen* pulse keeps its envelopes, carriers, frame and target; only the physical
Hamiltonian (field, static parameters including the tip field), the drive gain, or
the complex gain of each tone (line transfer function) is changed.  ``projected_scenario``
uses the adaptive real-waveform propagation in the projected branches (level L2) and
``full_scenario`` the complete driven 16-level Hamiltonian (level L4).
"""
import numpy as np
from .extended import integrate_extended, projected, full_operator, branch_targets
from .model import hamiltonian, fidelity
from .validation import envelope_function


def tone_gain_envelope(pr, x, tone_gain):
    """Envelope function with a complex gain per tone, a_j(t) -> c_j a_j(t).

    A line whose transfer function varies slowly over the bandwidth of one envelope
    multiplies tone j by c_j = H(f_j): |c_j| is the amplitude response, arg(c_j) the phase.
    """
    env = envelope_function(pr, x)
    c = np.asarray(tone_gain, complex)
    if c.shape != (pr.J,):
        raise ValueError('one complex gain per tone is required')
    return lambda t: env(t) * c


def projected_scenario(pr, x, B=None, p=None, gain=1., t0=0., tone_gain=None, max_step=.004):
    """L2 fidelity of the frozen pulse.  Returns (worst branch fidelity, branch fidelities, propagators)."""
    env = None if tone_gain is None else tone_gain_envelope(pr, x, tone_gain)
    scenario = (pr.B if B is None else B, pr.p if p is None else p, gain, t0)
    info, U = integrate_extended(pr, x, env=env, scenario=scenario, max_step=max_step)
    return info['worst'], info['fidelities'], U


def full_scenario(pr, x, B=None, p=None, gain=1., t0=0., tone_gain=None, dt=.00005, chunk=1000):
    """L4 fidelity of the frozen pulse in the complete driven 16-level model.

    The static Hamiltonian is that of (B, p); carriers, interaction-picture energies and
    target are those of the nominal calibration ``pr``.  The return block of each branch is
    taken between the adiabatic states of the perturbed Hamiltonian, and leakage counts as
    error.  Returns (worst fidelity, branch fidelities, leakage).
    """
    B = pr.B if B is None else B
    p = pr.p if p is None else p
    env = envelope_function(pr, x) if tone_gain is None else tone_gain_envelope(pr, x, tone_gain)
    H, _, _ = hamiltonian(B, p)
    O = full_operator(p, pr.mechanism)
    H = H - np.trace(H) / len(H) * np.eye(len(H))
    O = O - np.trace(O) / len(O) * np.eye(len(O))
    if np.max(np.abs(H.imag)) + np.max(np.abs(O.imag)) < 1e-13:
        H = H.real
        O = O.real
    _, _, V, _ = projected(B, p, pr.mechanism)
    N = int(np.ceil(pr.T / dt))
    dt = pr.T / N
    U = np.eye(len(H), dtype=complex)
    for lo in range(0, N, chunk):
        t = (np.arange(lo, min(N, lo + chunk)) + .5) * dt
        amps = np.array([env(float(tt)) for tt in t])
        w = gain * 2 * np.real(np.sum(amps * np.exp(-2j * np.pi * (t + t0)[:, None] * pr.freq), axis=1))
        lam, W = np.linalg.eigh(H[None] + w[:, None, None] * O[None])
        uk = (W * np.exp(-2j * np.pi * dt * lam)[:, None, :]) @ W.conj().swapaxes(-1, -2)
        for u in uk:
            U = u @ U
    targets = branch_targets(pr, t0)
    fs, leak = [], []
    for s in pr.active:
        v = V[s]
        block = v.conj().T @ U @ v
        block = np.exp(2j * np.pi * pr.E[s] * (pr.T + t0))[:, None] * block * np.exp(-2j * np.pi * pr.E[s] * t0)[None, :]
        norm = float(np.trace(block.conj().T @ block).real)
        fs.append(float((norm + abs(np.trace(targets[s].conj().T @ block)) ** 2) / (pr.d * (pr.d + 1))))
        leak.append(float(1 - norm / pr.d))
    return min(fs), fs, leak


def frame_from_tone_phases(pr, phases):
    """Diagonal frame change implied by static tone phases (rad), one array of level phases per active branch.

    With every tone resonant with one adjacent transition, a phase phi_j on tone j is
    equivalent, for the resonant couplings, to conjugating the gate by the diagonal
    unitary D = diag(exp(i theta_m)) whose level phases are the cumulative sums of the
    tone phases along the ladder.  The sign follows the co-rotating convention: the
    coupling <m|H|m+1> carries a_j for E_m > E_{m+1} and conj(a_j) otherwise.
    """
    if getattr(pr, 'tones', None) is not None:
        raise ValueError('frame_from_tone_phases requires the full carrier set')
    phases = np.asarray(phases, float)
    nl = pr.d - 1
    out = {}
    for k, s in enumerate(pr.carrier_branches):
        ph = phases[k * nl:(k + 1) * nl]
        sign = np.sign(pr.E[s, :-1] - pr.E[s, 1:])          # +1: a_j, -1: conj(a_j) on <m|H|m+1>
        # <m|H|m+1> -> exp(i sign phi) <m|H|m+1> equals D H D^dagger with theta_m - theta_{m+1} = sign*phi
        theta = np.r_[0., -np.cumsum(sign * ph)]
        out[s] = theta
    return out


def calibrated_frame_fidelity(pr, U, phases):
    """Fidelity to branch-dependent D_s G D_s^dagger, not the fixed target G.

    This reports a reference convention; no physical correction is applied. Its
    population-sequence interpretation requires constant phases and electron branch,
    a diagonal input and diagonal measurement throughout the comparison.
    """
    frames = frame_from_tone_phases(pr, phases)
    fs = []
    for k, s in enumerate(pr.active):
        if s not in frames:
            raise ValueError('active branch without carriers')
        D = np.exp(1j * frames[s])
        target = D[:, None] * branch_targets(pr)[s] * D.conj()[None, :]
        fs.append(float(fidelity(U[k], target)))
    return min(fs), fs
