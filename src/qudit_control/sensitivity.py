"""Static sensitivity of the nuclear transition frequencies, including the tip field.

Units: MHz, tesla, degrees.  The tip field enters the electron Zeeman term only
(exchange-like field) unless ``Parameters.tip_nuclear`` is non-zero.  Its
transverse component tilts the electron quantization axis by an angle theta,

    tan(theta) = g_t B_tip sin(phi) / [g_z (B + B_tip cos(phi))],

so that the hyperfine field seen by the nucleus in electron state s changes from
s A_z z to s (A_t sin(theta) x + A_z cos(theta) z).  To leading order every
adjacent transition of both combs moves by the same amount,

    delta_nu = -(A_z/4) theta^2 ,

which is quadratic in the transverse tip field and enhanced by (g_t/g_z)^2.
The functions below provide the exact 16-level sensitivities by central finite
differences and the leading-order expressions for comparison.
"""
from dataclasses import replace
import numpy as np
from .model import branches, MU_B

# axis -> (kind, finite-difference step, unit of the axis)
AXES = {
    'B': ('field', 2e-5, 'T'),
    'B_tip': ('param', 2e-5, 'T'),
    'tip_angle': ('param', 2e-3, 'deg'),
    'A_z': ('param', 2e-4, 'MHz'),
    'A_t': ('param', 2e-4, 'MHz'),
    'kappa': ('param', 2e-4, 'MHz'),
    'g_z': ('param', 2e-6, '1'),
    'g_t': ('param', 2e-6, '1'),
}


def transition_frequencies(B, p):
    """Physical (absolute) adjacent transition frequencies in MHz.

    Shape (2, d-1): row 0 is the lower electron state (g), row 1 the upper (e);
    column k is the transition between the basis levels m_k and m_{k+1}
    (m = +I, ..., -I).
    """
    E, _, _, _ = branches(B, p)
    return np.abs(np.diff(E, axis=1))


def perturbed(B, p, axis, value):
    """Return (B', p') with ``axis`` displaced by ``value`` (same units as AXES)."""
    if axis not in AXES:
        raise ValueError(f'unknown axis {axis}')
    if AXES[axis][0] == 'field':
        return B + value, p
    return B, replace(p, **{axis: getattr(p, axis) + value})


def frequency_sensitivity(B, p, axis, step=None):
    """Central finite difference d(nu)/d(axis) of every transition, shape (2, d-1)."""
    h = AXES[axis][1] if step is None else step
    plus = transition_frequencies(*perturbed(B, p, axis, +h))
    minus = transition_frequencies(*perturbed(B, p, axis, -h))
    return (plus - minus) / (2 * h)


def frequency_shift(B, p, axis, value):
    """Exact shift nu(axis + value) - nu(axis) of every transition, shape (2, d-1)."""
    return transition_frequencies(*perturbed(B, p, axis, value)) - transition_frequencies(B, p)


def electron_tilt(B, p):
    """Tilt (rad) of the electron quantization axis away from the external field."""
    phi = np.deg2rad(p.tip_angle)
    return float(np.arctan2(p.g_t * p.B_tip * np.sin(phi), p.g_z * (B + p.B_tip * np.cos(phi))))


def transverse_tip_field(p):
    """Transverse component of the tip field (T)."""
    return float(p.B_tip * np.sin(np.deg2rad(p.tip_angle)))


def comb_shift_from_tilt(B, p):
    """Leading-order shift (MHz) of every nuclear transition caused by the tilt: -(A_z/2)(1-cos theta)."""
    th = electron_tilt(B, p)
    return float(-0.5 * p.A_z * (1 - np.cos(th)))


def analytic_tip_sensitivity(B, p):
    """Leading-order comb sensitivities to the tip field (same for all lines of both combs).

    Returns a dictionary with the tilt, the static comb shift and the derivatives
    with respect to the tip-field magnitude, its angle, and its transverse
    component at fixed longitudinal component.
    """
    phi = np.deg2rad(p.tip_angle)
    bx = p.g_t * p.B_tip * np.sin(phi)
    bz = p.g_z * (B + p.B_tip * np.cos(phi))
    th = np.arctan2(bx, bz)
    den = bx * bx + bz * bz
    # d theta / d B_tip and d theta / d phi (phi in rad)
    dth_dBt = (bz * p.g_t * np.sin(phi) - bx * p.g_z * np.cos(phi)) / den
    dth_dphi = (bz * p.g_t * p.B_tip * np.cos(phi) + bx * p.g_z * p.B_tip * np.sin(phi)) / den
    dth_dBx = bz * p.g_t / den            # transverse tip-field component, longitudinal one fixed
    dnu_dth = -0.5 * p.A_z * np.sin(th)
    return dict(
        tilt_rad=float(th), tilt_deg=float(np.rad2deg(th)),
        transverse_tip_field_T=float(p.B_tip * np.sin(phi)),
        static_comb_shift_MHz=float(-0.5 * p.A_z * (1 - np.cos(th))),
        dnu_dBtip_MHz_per_T=float(dnu_dth * dth_dBt),
        dnu_dangle_MHz_per_deg=float(dnu_dth * dth_dphi * np.pi / 180),
        dnu_dBtransverse_MHz_per_T=float(dnu_dth * dth_dBx),
        g_anisotropy_enhancement=float((p.g_t / p.g_z) ** 2),
        electron_splitting_MHz=float(MU_B * np.sqrt(den)),
    )


def comb_detuning_coefficients(B, p):
    """Mean and spread over the 14 lines of d(nu)/d(axis) for the calibration axes.

    ``mean`` is the common displacement of a comb (a comb detuning), ``spread`` the
    largest deviation of a line from its comb mean (a change of the comb spacing).
    """
    out = {}
    for axis in ('B', 'B_tip', 'tip_angle', 'A_z', 'kappa'):
        s = frequency_sensitivity(B, p, axis)
        out[axis] = dict(unit='MHz per ' + AXES[axis][2], lower_mean=float(s[0].mean()), upper_mean=float(s[1].mean()),
                         lower_spread=float(np.max(np.abs(s[0] - s[0].mean()))),
                         upper_spread=float(np.max(np.abs(s[1] - s[1].mean()))),
                         per_line=s.tolist())
    return out


def detuning_infidelity_coefficient(I=3.5):
    """Coefficient c in 1-F ~ c (delta T)^2 for a resonant collective pi/2 rotation of duration T
    with the same detuning delta on every link (delta T in cycles), small-error limit.

    The error generator is 2 pi delta T times the time average of I_z in the toggling frame,
    (2/pi)(I_z + I_x), and 1-F = [d/(d+1)] eps^2 I(I+1)/3 for a rotation by eps about a unit axis.
    """
    d = int(2 * I + 1)
    eps = 2 * np.pi * (2 / np.pi) * np.sqrt(2)      # per unit delta*T
    return float(d / (d + 1) * I * (I + 1) / 3 * eps ** 2)
