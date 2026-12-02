"""Draw every figure of the paper and of the Supplementary Information from archived results.

Nothing here computes physics beyond reading results/*.json|csv and evaluating stored
pulse envelopes for display.  The style is defined once in scripts/figstyle.py and the
data access shared with the table builder in scripts/paper_data.py.

Usage: python scripts/build_figures.py [--only fig1,fig2,...]
Writes figures/<name>.{pdf,png,svg} (main figures also .eps) and figure_data/<name>.csv.
"""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1'); os.environ.setdefault('OMP_NUM_THREADS', '1')
import sys, json, argparse
from pathlib import Path
import numpy as np
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / 'src')); sys.path.insert(0, str(ROOT / 'scripts'))
import figstyle as fs
from figstyle import C, plt, patches, FS
from paper_data import (R, j, _load, NOMP, NU16, OMEGA_PER_U, K_PER_MHZ, NOMINAL_CASES, COMP_CASES, seq_of, shift_record, operator_table,
                        shift_slopes, comb_coefficients, error_budget)
from qudit_control.io import load_pulse
from qudit_control.validation import envelope_function
F = ROOT / 'figures'; D = ROOT / 'figure_data'
F.mkdir(exist_ok=True); D.mkdir(exist_ok=True)
fs.apply()
MANIFEST = []
FIGURES = {}
MAIN_FORMATS = ('pdf', 'png', 'svg', 'eps')


def figure(name):
    def deco(fn):
        FIGURES[name] = fn
        return fn
    return deco


def done(fig, name, data=None, sources=(), main=False):
    fs.save(fig, F, name, formats=MAIN_FORMATS if main else ('pdf', 'png', 'svg'))
    if isinstance(data, pd.DataFrame):
        data.to_csv(D / f'{name}.csv', index=False)
    MANIFEST.append(dict(figure=name, source_files=';'.join(sources), data_csv=f'figure_data/{name}.csv' if data is not None else ''))
    print('figure', name, flush=True)


# =====================================================================================
# FIGURE 1: platform, operating cycle, level scheme, spectrum
# =====================================================================================
@figure('fig1')
def fig1():
    comb = pd.read_csv(R / 'comb_spectrum.csv')
    spec = pd.read_csv(R / 'field_spectrum_new.csv'); spec = spec[spec.scenario == 'anisotropic']
    unc = pd.read_csv(R / 'source_uncertainty_intervals.csv')
    pr, x, _ = load_pulse(ROOT, 'nominal_nuclear_B1.6_single')
    W, H = fs.FULL, 4.75
    fig = plt.figure(figsize=(W, H))

    # ---------------------------------------------------------------- a: junction
    ra = (0.005, 0.50, 0.355, 0.475)
    a = fig.add_axes(ra); a.set_axis_off()
    asp = (ra[2] * W) / (ra[3] * H); a.set_ylim(0, 10); a.set_xlim(0, 10 * asp)        # equal data aspect
    ag = '#c9ced4'; mgc = '#8fa5bb'; oc = '#dde5ee'
    a.add_patch(patches.Rectangle((1.45, .25), 7.75, 1.35, color=ag, lw=0))
    a.text(1.75, .92, 'Ag(100)', ha='left', va='center', fontsize=FS - .6, color=C['ink2'])
    xs = 1.9 + .78 * np.arange(10)
    for row, y in enumerate((2.02, 2.80)):                              # two MgO layers, rock-salt stacking (side view)
        for k, xx in enumerate(xs):
            is_o = (k + row) % 2 == 1
            a.add_patch(patches.Circle((xx, y), .35 if is_o else .25, facecolor=oc if is_o else mgc, edgecolor='#a7b4c2', lw=.4))
    xo = xs[4]                                                           # top layer (row 1): k = 4 is an oxygen atom
    a.text(9.45, 2.41, 'MgO\n(2 layers)', ha='left', va='center', fontsize=FS - .8, color=C['ink2'], linespacing=1.1)
    yti = 3.86
    a.add_patch(patches.Circle((xo, yti), .56, facecolor='#55657a', edgecolor='none'))
    a.text(xo, yti - .02, 'Ti', ha='center', va='center', fontsize=FS - .2, color='white', fontweight='bold')
    # tip with a magnetic apex
    apex = 5.75
    a.add_patch(patches.Polygon([[xo - 1.7, 9.95], [xo + 1.7, 9.95], [xo + .30, apex + .52], [xo - .30, apex + .52]], closed=True, facecolor='#8a95a1', edgecolor='none'))
    for dx, dy in ((0, 0), (-.29, .43), (.29, .43)):
        a.add_patch(patches.Circle((xo + dx, apex + dy + .05), .225, facecolor=C['violet'], edgecolor='white', lw=.5))
    a.text(xo, 9.1, 'STM tip', ha='center', va='center', fontsize=FS - .4, color='white')
    a.annotate('magnetic apex', xy=(xo + .5, apex + .45), xytext=(xo + 1.75, apex + 1.0), fontsize=FS - .8, color=C['ink2'], ha='left', va='center',
               arrowprops=dict(arrowstyle='-', color=C['axis'], lw=.5, shrinkA=1, shrinkB=1))
    # external field (left) and tilted tip field acting on the electron
    bx = 1.7
    a.annotate('', xy=(bx, 6.25), xytext=(bx, 3.45), arrowprops=dict(arrowstyle='-|>', color=C['ink'], lw=1.1, mutation_scale=8, shrinkA=0, shrinkB=0))
    a.text(bx - .2, 5.25, '$B$', ha='right', va='center', fontsize=FS + .3)
    tx = xo - 1.25; ang = np.deg2rad(17.)                                # tilt exaggerated in the drawing (model: 5 degrees)
    a.plot([tx, tx], [3.45, 5.55], color=C['axis'], lw=.5, ls=(0, (2, 2)))
    a.annotate('', xy=(tx - 2.05 * np.sin(ang), 3.45 + 2.05 * np.cos(ang)), xytext=(tx, 3.45), arrowprops=dict(arrowstyle='-|>', color=C['violet'], lw=1.1, mutation_scale=8, shrinkA=0, shrinkB=0))
    a.add_patch(patches.Arc((tx, 3.45), 2.5, 2.5, angle=0, theta1=90, theta2=90 + np.rad2deg(ang), color=C['mute'], lw=.5))
    a.text(tx - .19, 4.98, r'$\varphi$', ha='center', va='center', fontsize=FS - .6, color=C['ink2'])
    a.text(tx - 2.05 * np.sin(ang) - .12, 3.45 + 2.05 * np.cos(ang) + .12, r'$B_{\rm tip}$', ha='center', va='bottom', fontsize=FS)
    # the two spins of the atom
    sx = xo + .95
    a.annotate('', xy=(sx, 4.62), xytext=(sx, 3.2), arrowprops=dict(arrowstyle='-|>', color=C['ink'], lw=1.0, mutation_scale=7, shrinkA=0, shrinkB=0))
    a.text(sx + .22, 4.28, 'electron spin $S=1/2$', ha='left', va='center', fontsize=FS - .6)
    a.text(sx + .22, 3.58, 'nuclear spin $I=7/2$', ha='left', va='center', fontsize=FS - .6)
    # bias line: one line carries the DC bias and every RF signal; the tunnel current is the read-out
    wx = .55
    a.plot([xo - 1.7, wx, wx, 1.45], [9.6, 9.6, .92, .92], color=C['ink2'], lw=.7, solid_capstyle='butt', solid_joinstyle='miter')
    a.add_patch(patches.Circle((wx, 7.7), .46, facecolor='white', edgecolor=C['ink2'], lw=.7, zorder=3))
    tt = np.linspace(-.27, .27, 60); a.plot(wx + tt, 7.7 + .19 * np.sin(2 * np.pi * tt / .27), color=C['aqua'], lw=.9, zorder=4)
    a.text(wx + .62, 7.98, r'$V_{\rm DC}+V_{\rm RF}(t)$', ha='left', va='center', fontsize=FS - .3)
    a.text(wx + .62, 7.38, 'one line', ha='left', va='center', fontsize=FS - 1.0, color=C['mute'])
    a.annotate('', xy=(wx, 2.3), xytext=(wx, 3.3), arrowprops=dict(arrowstyle='-|>', color=C['ink2'], lw=.7, mutation_scale=6, shrinkA=0, shrinkB=0))
    a.text(wx + .22, 2.85, '$I$', ha='left', va='center', fontsize=FS - .2)
    a.text(0.0, 9.92, 'a', fontsize=FS + 2.5, fontweight='bold', va='top', ha='left')

    # ---------------------------------------------------------------- b: operating cycle
    b = fig.add_axes((0.385, 0.50, 0.315, 0.475)); b.set_axis_off(); b.set_xlim(-1.75, 10.9); b.set_ylim(-.75, 10.4)
    t0, t1, t2, t3 = .0, 3.0, 5.9, 9.4                                  # initialise | gate | read out
    b.add_patch(patches.Rectangle((t1, .05), t2 - t1, 8.55, facecolor='#e6f0fc', edgecolor='none'))
    for xx, lab, sub in (((t0 + t1) / 2, 'Initialize', 'pump or herald'), ((t1 + t2) / 2, 'Gate', 'this work'), ((t2 + t3) / 2, 'Read out', 'single shot')):
        b.text(xx, 9.95, lab, ha='center', va='center', fontsize=FS, fontweight='bold')
        b.text(xx, 9.12, sub, ha='center', va='center', fontsize=FS - 1.1, color=C['mute'])
    lanes = [(6.95, 'DC bias'), (4.85, 'RF, MHz'), (2.85, 'RF, GHz'), (.75, 'Current')]
    for y, lab in lanes:
        b.text(-.2, y + .45, lab, ha='right', va='center', fontsize=FS - .8, color=C['ink2'])
    # DC bias: on, zero during the gate, on
    y = lanes[0][0]; b.plot([t0, t1 - .22, t1 - .22, t2 + .22, t2 + .22, t3], [y + .9, y + .9, y, y, y + .9, y + .9], color=C['ink2'], lw=1.1, solid_joinstyle='miter')
    b.text((t1 + t2) / 2, y + .22, 'zero', ha='center', va='bottom', fontsize=FS - 1.0, color=C['mute'])
    # multitone burst: the actual waveform of the 12-us seven-tone pulse
    env = envelope_function(pr, x); tw = np.linspace(0, pr.T, 1500)
    u = 2 * np.real(np.sum(env(tw) * np.exp(-2j * np.pi * tw[:, None] * pr.freq), axis=1)); u = u / np.max(np.abs(u))
    y = lanes[1][0]; b.plot(t1 + .1 + (t2 - t1 - .2) * tw / pr.T, y + .45 + .85 * u, color=C['aqua'], lw=.4)
    b.plot([t0, t1 + .1], [y + .45, y + .45], color=C['aqua'], lw=.9); b.plot([t2 - .1, t3], [y + .45, y + .45], color=C['aqua'], lw=.9)
    # ESR probe during the read-out
    y = lanes[2][0]; tp = np.linspace(t2 + .4, t3 - .15, 600)
    b.plot([t0, t2 + .4], [y + .45, y + .45], color=C['orange'], lw=.9)
    b.plot(tp, y + .45 + .62 * np.sin(2 * np.pi * (tp - tp[0]) / .125), color=C['orange'], lw=.4)
    b.plot([t3 - .15, t3], [y + .45, y + .45], color=C['orange'], lw=.9)
    # tunnel current: two levels in the read-out window
    y = lanes[3][0]
    b.plot([t0, t1 - .22, t1 - .22, t2 + .22, t2 + .22], [y + .45, y + .45, y - .1, y - .1, y + .45], color=C['ink2'], lw=.9, solid_joinstyle='miter')
    b.plot([t2 + .22, t2 + .22, t3], [y + .45, y + 1.05, y + 1.05], color=C['blue'], lw=1.1, solid_joinstyle='miter')
    b.plot([t2 + .22, t3], [y + .45, y + .45], color=C['ink2'], lw=.9)
    b.text(t3 + .12, y + 1.08, r'$m=-\frac{7}{2}$', ha='left', va='center', fontsize=FS - 1.0, color=C['ink2'])
    b.text(t3 + .12, y + .4, 'other', ha='left', va='center', fontsize=FS - 1.0, color=C['ink2'])
    for xx, lab in (((t0 + t1) / 2, 'ms to s'), ((t1 + t2) / 2, r'12 $\mu$s'), ((t2 + t3) / 2, 'tens of ms')):
        b.text(xx, -.42, lab, ha='center', va='center', fontsize=FS - .9, color=C['ink2'])
    b.text(-1.75, 10.32, 'b', fontsize=FS + 2.5, fontweight='bold', va='top', ha='left')

    # ---------------------------------------------------------------- c: level scheme
    c = fig.add_axes((0.725, 0.50, 0.27, 0.475)); c.set_axis_off(); c.set_xlim(-2.6, 12.0); c.set_ylim(-1.55, 10.6)
    Eg, Ee = pr.E[0], pr.E[1]
    assert Eg[0] < Eg[-1] and Ee[0] > Ee[-1], 'unexpected level ordering in the level scheme'

    def ladder(x0, Es, col):
        y = 0.55 + 7.3 * (Es - Es.min()) / (Es.max() - Es.min())
        for yy in y:
            c.plot([x0, x0 + 2.7], [yy, yy], color=col, lw=1.3, solid_capstyle='butt')
        for k in range(7):
            c.annotate('', xy=(x0 + 1.35, y[k + 1]), xytext=(x0 + 1.35, y[k]), arrowprops=dict(arrowstyle='<->', color=C['aqua'], lw=.7, mutation_scale=4.5, shrinkA=.5, shrinkB=.5))
        return y
    yg = ladder(.9, Eg, C['blue']); ye = ladder(7.0, Ee, C['orange'])
    c.text(2.25, 9.45, 'lower electron\nstate $g$', ha='center', va='center', fontsize=FS - .6, linespacing=1.1)
    c.text(8.35, 9.45, 'upper electron\nstate $e$', ha='center', va='center', fontsize=FS - .6, linespacing=1.1)
    c.text(.72, yg[0], r'$m=+\frac{7}{2}$', fontsize=FS - .8, ha='right', va='center', color=C['ink2'])
    c.text(.72, yg[-1], r'$-\frac{7}{2}$', fontsize=FS - .8, ha='right', va='center', color=C['ink2'])
    c.text(9.88, ye[0], r'$+\frac{7}{2}$', fontsize=FS - .8, ha='left', va='center', color=C['ink2'])
    c.text(9.88, ye[-1], r'$-\frac{7}{2}$', fontsize=FS - .8, ha='left', va='center', color=C['ink2'])
    c.annotate('', xy=(5.3, 7.1), xytext=(5.3, 1.3), arrowprops=dict(arrowstyle='<->', color=C['mute'], lw=.6, mutation_scale=6))
    c.text(5.3, 4.2, r'$\nu_e$' + '\n13 GHz', fontsize=FS - .9, color=C['mute'], ha='center', va='center', linespacing=1.15,
           bbox=dict(boxstyle='square,pad=0.2', fc='white', ec='none'))
    fg = np.sort(np.abs(np.diff(Eg))); fe = np.sort(np.abs(np.diff(Ee)))
    c.text(2.25, -.75, f'7 tones\n{fg[0]:.0f}\u2013{fg[-1]:.0f} MHz', ha='center', va='center', fontsize=FS - .9, color=C['ink2'], linespacing=1.15)
    c.text(8.35, -.75, f'7 tones\n{fe[0]:.0f}\u2013{fe[-1]:.0f} MHz', ha='center', va='center', fontsize=FS - .9, color=C['ink2'], linespacing=1.15)
    c.text(-2.6, 10.52, 'c', fontsize=FS + 2.5, fontweight='bold', va='top', ha='left')

    # ---------------------------------------------------------------- d: the two combs versus field
    d = fig.add_axes((0.085, 0.085, 0.435, 0.315)); fs.grid(d)
    for br, col, lab in (('ground', C['blue'], 'lower electron state $g$'), ('excited', C['orange'], 'upper electron state $e$')):
        g = comb[comb.branch == br]
        for k, (lk, gg) in enumerate(g.groupby('link')):
            d.plot(gg.B_T, gg.f_MHz, color=col, lw=1.0, label=lab if k == 0 else None)
    fields = (1.03, 1.35, 1.6, 1.714)
    for Bv, txt, ha, dx in ((1.03, '1.03 T', 'center', 0), (1.35, '1.35 T', 'center', 0), (1.6, '1.6 T', 'right', .015), (1.714, '1.714 T', 'left', -.015)):
        d.axvline(Bv, color=C['deemph'], lw=.6, zorder=1)
        d.text(Bv + dx, 81.2, txt, ha=ha, va='bottom', fontsize=FS - .9, color=C['ink2'])
    d.set_xlim(.6, 1.9); d.set_ylim(48.5, 80.8); d.set_xlabel('External field $B$ (T)'); d.set_ylabel('Nuclear transition\nfrequency (MHz)')
    d.legend(loc='lower left', ncol=2, bbox_to_anchor=(.0, 1.115), handlelength=1.4, borderaxespad=0)
    fig.text(0.005, 0.47, 'd', fontsize=FS + 2.5, fontweight='bold', va='top', ha='left')

    # ---------------------------------------------------------------- e: distance between the combs
    e = fig.add_axes((0.625, 0.085, 0.365, 0.315)); fs.grid(e)
    e.plot(spec.B_T, spec.inter_MHz, color=C['ink'], lw=1.3)
    offs = {1.03: (0, .12, 'center', 'bottom'), 1.35: (-.035, .02, 'right', 'bottom'), 1.6: (.035, -.03, 'left', 'top'), 1.714: (-.035, .06, 'right', 'bottom')}
    for Bv in fields:
        val = float(np.interp(Bv, spec.B_T, spec.inter_MHz)); dx, dy, ha, va = offs[Bv]
        e.plot([Bv], [val], **fs.marker_kw(C['blue'], 'o', ms=5.4), ls='none', zorder=4)
        e.text(Bv + dx, val + dy, f'{val:.2f} MHz', ha=ha, va=va, fontsize=FS - .8, color=C['ink2'])
    # Conservative quadrupole sensitivity interval at the retained nominal nuclear g factor.
    row = unc[(unc.sigma_k47_MHz > 1) & (unc.source_gamma == 'bulk_coefficient')].iloc[0]
    yb = 2.08
    e.plot([row.B_lower_T, row.B_upper_T], [yb, yb], color=C['deemph'], lw=1.2, solid_capstyle='butt')
    for xx in (row.B_lower_T, row.B_upper_T):
        e.plot([xx, xx], [yb - .06, yb + .06], color=C['deemph'], lw=1.0, solid_capstyle='butt')
    e.plot([row.B_r1_T, row.B_r1_T], [yb - .06, yb + .06], color=C['deemph'], lw=1.0, solid_capstyle='butt')
    e.text(row.B_upper_T + .03, yb, 'range of this maximum\nin the quadrupole\nsensitivity scan', ha='left', va='center', fontsize=FS - 1.1, color=C['mute'], linespacing=1.1)
    e.set_xlim(.65, 1.8); e.set_ylim(0, 2.42); e.set_xlabel('External field $B$ (T)'); e.set_ylabel('Distance between\nthe two combs (MHz)')
    e.set_yticks([0, .5, 1., 1.5])
    fig.text(0.555, 0.47, 'e', fontsize=FS + 2.5, fontweight='bold', va='top', ha='left')
    done(fig, 'fig1_platform', comb, ['comb_spectrum.csv', 'field_spectrum_new.csv', 'source_uncertainty_intervals.csv', 'nominal_nuclear_B1.6_single.json'], main=True)


# =====================================================================================
# FIGURE 2: the multitone pulse, the number of tones and the gate duration
# =====================================================================================
def waveform(pr, x, t):
    env = envelope_function(pr, x)
    return 2 * np.real(np.sum(env(t) * np.exp(-2j * np.pi * t[:, None] * pr.freq), axis=1))


@figure('fig2')
def fig2():
    pr, x, _ = load_pulse(ROOT, 'nominal_nuclear_B1.6_single')
    fig = plt.figure(figsize=(fs.FULL, 4.55))
    top, h1 = .585, .355; bot, h2 = .105, .33

    # ---------------------------------------------------------------- a: the real waveform
    a = fig.add_axes((.07, top, .30, h1)); fs.grid(a)
    t = np.linspace(0, pr.T, 48001); u = 1e3 * waveform(pr, x, t)
    a.plot(t, u, color=C['blue'], lw=.3, rasterized=True)
    a.set_xlim(0, pr.T); a.set_ylim(-470, 900); a.set_yticks([-400, -200, 0, 200, 400])
    a.set_xlabel(r'Time ($\mu$s)'); a.set_ylabel('Waveform $u(t)$ (kHz)', y=.34)
    t0z, t1z = 5.0, 5.5
    a.plot([t0z, t0z, t1z, t1z], [430, 470, 470, 430], color=C['ink2'], lw=.6, solid_joinstyle='miter')
    ins = a.inset_axes((.30, .70, .67, .29)); tz = np.linspace(t0z, t1z, 2000)
    ins.plot(tz, 1e3 * waveform(pr, x, tz), color=C['blue'], lw=.6)
    ins.set_xlim(t0z, t1z); ins.set_ylim(-470, 470); ins.set_xticks([t0z, 5.25, t1z], [f'{t0z:g}', '5.25', f'{t1z:g} ' + r'$\mu$s']); ins.set_yticks([])
    ins.tick_params(labelsize=FS - 1.2, length=1.5, pad=1.5)
    ins.spines['left'].set_visible(False); ins.set_facecolor('white')
    a.annotate('', xy=(.30 * pr.T + .1, 610), xytext=((t0z + t1z) / 2, 475), arrowprops=dict(arrowstyle='-', color=C['ink2'], lw=.5, shrinkA=0, shrinkB=0))
    a.spines['left'].set_bounds(-470, 470)
    a.set_title('One waveform on one line', loc='left', fontsize=FS + .3)
    fs.panel(a, 'a', x=-.22, y=1.035)

    # ---------------------------------------------------------------- b: its spectrum
    b = fig.add_axes((.455, top, .215, h1)); fs.grid(b)
    dt = 1e-3; ts = np.arange(0, pr.T, dt); us = waveform(pr, x, ts); nfft = 2 ** 19
    spec = np.abs(np.fft.rfft(us, nfft)) ** 2; fr = np.fft.rfftfreq(nfft, dt); spec /= spec.max()
    sel = (fr > 44) & (fr < 79); frs = fr[sel]; sp = spec[sel]
    w = int(round(.09 / (frs[1] - frs[0])))                      # one side-lobe period (1/T): upper envelope of the spectrum
    up = pd.Series(sp).rolling(2 * w + 1, center=True, min_periods=1).max().values
    b.fill_between(frs, 1e-8, up, color=fs.tint(C['blue'], .18), lw=0)
    b.plot(frs, up, color=C['blue'], lw=.9)
    fs.logy(b, 1e-7, 60); b.set_xlim(47, 75.5); b.set_yticks([1e-6, 1e-4, 1e-2, 1])
    fmid = np.sort(pr.freq)
    b.annotate('', xy=(fmid[3], 5.5), xytext=(fmid[4], 5.5), arrowprops=dict(arrowstyle='<->', color=C['ink2'], lw=.6, mutation_scale=5, shrinkA=0, shrinkB=0))
    b.text((fmid[3] + fmid[4]) / 2, 9, f'{abs(fmid[4] - fmid[3]):.1f} MHz', ha='center', va='bottom', fontsize=FS - .9, color=C['ink2'])
    b.set_xlabel('Frequency (MHz)'); b.set_ylabel('Power spectrum (norm.)')
    b.set_title('Seven tones', loc='left', fontsize=FS + .3)
    fs.panel(b, 'b', x=-.33, y=1.035)

    # ---------------------------------------------------------------- c: the seven envelopes
    c = fig.add_axes((.755, top, .235, h1)); c.set_axisbelow(True)
    env = envelope_function(pr, x); tt = np.linspace(0, pr.T, 801); aa = 1e3 * np.abs(env(tt)); order = np.argsort(pr.freq)[::-1]; step = 34.
    for row, k in enumerate(order):
        base = -row * step
        c.fill_between(tt, base, base + aa[:, k], color=fs.tint(C['blue'], .18), lw=0)
        c.plot(tt, base + aa[:, k], color=C['blue'], lw=.9)
        c.plot([0, pr.T], [base, base], color=C['axis'], lw=.4)
        c.text(-.35, base + 6, f'{pr.freq[k]:.1f}', ha='right', va='center', fontsize=FS - .9, color=C['ink2'])
    c.text(-.35, 39, 'MHz', ha='right', va='center', fontsize=FS - .9, color=C['mute'])
    c.plot([pr.T + .45, pr.T + .45], [0, 25], color=C['ink2'], lw=.9, solid_capstyle='butt', clip_on=False)
    c.text(pr.T + .75, 12.5, '25 kHz', rotation=90, ha='left', va='center', fontsize=FS - 1.0, color=C['ink2'])
    c.set_xlim(0, pr.T); c.set_ylim(-6 * step - 4, 44); c.set_yticks([]); c.spines['left'].set_visible(False)
    c.set_xlabel(r'Time ($\mu$s)')
    c.set_title('Envelope of each tone', loc='left', fontsize=FS + .3)
    fs.panel(c, 'c', x=-.2, y=1.035)
    envdata = pd.DataFrame({'time_us': tt}); envdata = pd.concat([envdata, pd.DataFrame(aa, columns=[f'tone_{k}_{pr.freq[k]:.3f}MHz_kHz' for k in range(pr.J)])], axis=1)

    # ---------------------------------------------------------------- d: unshaped versus optimised pulses
    d = fig.add_axes((.07, bot, .30, h2)); fs.grid(d); rows = []
    for i, (n, lab) in enumerate(NOMINAL_CASES):
        v = j('validation_' + n); plain = v['plain_multitone']['worst']; opt = v['full_electron'][-1]['worst']
        rows.append(dict(name=n, optimized_full_fidelity=opt, plain_projected_fidelity=plain, peak_tone_kHz=1e3 * v['resources']['peak_tone_MHz'],
                         halfband_MHz=v['resources']['envelope_99pct_power_halfband_MHz']))
        d.plot([i, i], [1 - plain, 1 - opt], color=C['axis'], lw=1.0, zorder=1, solid_capstyle='butt')
        d.plot([i], [1 - plain], ls='none', zorder=3, **fs.marker_kw(C['orange'], 's'))
        d.plot([i], [1 - opt], ls='none', zorder=3, **fs.marker_kw(C['blue'], 'o'))
    d.plot([], [], ls='none', label='unshaped (constant amplitudes)', **fs.marker_kw(C['orange'], 's'))
    d.plot([], [], ls='none', label='optimized, complete 16-level model', **fs.marker_kw(C['blue'], 'o'))
    fs.logy(d, 3e-6, 2.5); d.set_xlim(-.55, 4.55); d.set_xticks(range(5), [lab for _, lab in NOMINAL_CASES]); d.tick_params(axis='x', length=0)
    fs.threshold(d, 1e-2, '1% error', x=.985)
    d.set_ylabel('Gate infidelity $1-F$')
    d.legend(loc='lower left', bbox_to_anchor=(-.01, 1.0), ncol=1, borderaxespad=.2, handletextpad=.3)
    fs.panel(d, 'd', x=-.22, y=1.16)
    nom = pd.DataFrame(rows)

    # ---------------------------------------------------------------- e: number of tones
    e = fig.add_axes((.47, bot, .20, h2)); fs.grid(e)
    tn = _load(R / 'tone_number_study.json')
    if tn:
        sm = pd.DataFrame(tn['summary']).sort_values('n_tones')
        sub = pd.DataFrame(tn['subsets'])
        rng = np.random.default_rng(5)
        e.plot(sub.n_tones + rng.uniform(-.17, .17, len(sub)), sub.L2_fidelity, ls='none', marker='o', ms=2.0, color=fs.tint(C['deemph'], .65), markeredgewidth=0, label='every choice of tones')
        e.plot(sm.n_tones, sm.best_L2_fidelity, lw=1.1, label='best choice', **fs.marker_kw(C['blue'], 'o'))
        e.plot(sm.n_tones[:-1], sm.max_block_bound[:-1], color=C['ink'], lw=.9, ls=(0, (1, 1.6)), label='bound with omitted\nlinks undriven')
        s6 = sm[sm.n_tones == 6].iloc[0]; s7 = sm[sm.n_tones == 7].iloc[0]
        e.text(6.82, s7.best_L2_fidelity - .012, fs.percent(s7.best_L2_fidelity, 4), ha='right', va='top', fontsize=FS - .9, color=C['ink2'])
        e.text(6.22, s6.best_L2_fidelity - .01, fs.percent(s6.best_L2_fidelity, 0), ha='left', va='center', fontsize=FS - .9, color=C['ink2'])
        sub.drop(columns=['carriers_MHz']).to_csv(D / 'fig2_pulses_tone_subsets.csv', index=False)
    e.set_ylim(0, 1.06); e.set_yticks([0, .25, .5, .75, 1.]); e.set_xlim(.5, 7.5); e.set_xticks(range(1, 8))
    e.set_xlabel('Number of tones'); e.set_ylabel('Gate fidelity $F$')
    hh, ll = e.get_legend_handles_labels()
    if hh:
        e.legend([hh[1], hh[0], hh[2]], ['best choice', 'every choice', 'bound: omitted\nlinks undriven'], loc='lower left', bbox_to_anchor=(-.03, 1.0), ncol=2, borderaxespad=.2, handletextpad=.3, columnspacing=.8, handlelength=1.3)
    fs.panel(e, 'e', x=-.3, y=1.16)

    # ---------------------------------------------------------------- f: gate duration
    f = fig.add_axes((.765, bot, .225, h2)); fs.grid(f)
    gd = R / 'gate_duration_study.csv'
    if gd.exists():
        g = pd.read_csv(gd)
        for (lab, col, mk) in (('14 tones, 1.35 T', C['orange'], 's'), ('14 tones, 1.6 T', C['blue'], 'o'), ('7 tones, 1.6 T', C['aqua'], 'D')):
            gg = g[g.case == lab].sort_values('T_us')
            if len(gg):
                f.plot(gg.T_us, gg.L2_infidelity, lw=1.1, ms=3.8, label=', '.join(lab.split(', ')[::-1]), **fs.marker_kw(col, mk))
        g.to_csv(D / 'fig2_pulses_duration.csv', index=False)
    fs.logy(f, 1e-6, 2.5); f.set_xscale('log'); f.set_xlim(1.25, 29); f.set_xticks([1.5, 3, 6, 12, 24], ['1.5', '3', '6', '12', '24']); f.xaxis.set_minor_locator(plt.NullLocator())
    f.set_xlabel(r'Gate duration $T$ ($\mu$s)'); f.set_ylabel('Gate infidelity $1-F$')
    fs.threshold(f, 1e-2, '1% error', x=.985)
    f.legend(loc='lower left', bbox_to_anchor=(-.01, 1.0), ncol=2, borderaxespad=.2, handletextpad=.3, columnspacing=.9, handlelength=1.6)
    fs.panel(f, 'f', x=-.3, y=1.16)
    done(fig, 'fig2_pulses', nom, ['validation_nominal_*.json', 'tone_number_study.json', 'gate_duration_study.csv', 'nominal_nuclear_B1.6_single.json'], main=True)
    envdata.to_csv(D / 'fig2_pulses_envelopes.csv', index=False)


# =====================================================================================
# FIGURE 3: start-time dependence and composable gates
# =====================================================================================
@figure('fig3')
def fig3():
    fig = plt.figure(figsize=(fs.FULL, 2.95))
    bot, hgt = .345, .57
    # ---------------------------------------------------------------- a: short start-time scans of the nominal pulses
    a = fig.add_axes((.075, bot, .235, hgt)); fs.grid(a); scanrows = []
    specs = [('nominal_N_B1.35_dual', '1.35 T, 14 tones', C['orange'], 's'), ('nominal_N_B1.6_dual', '1.6 T, 14 tones', C['blue'], 'o'), ('nominal_nuclear_B1.6_single', '1.6 T, 7 tones', C['aqua'], 'D')]
    for n, lab, col, mk in specs:
        sc = j(f'start_time_{n}'); g = sorted(sc['scan'], key=lambda z: z['t0_us'])
        a.plot([z['t0_us'] for z in g], [1 - z['worst'] for z in g], lw=1.0, ms=3.4, label=lab, **fs.marker_kw(col, mk))
        scanrows += [dict(pulse=n, t0_us=z['t0_us'], fidelity=z['worst']) for z in g]
    fs.logy(a, 3e-6, 1.5); a.set_xlim(-.35, 10.35)
    fs.threshold(a, 1e-2, '1% error', x=.975, ha='right')
    a.set_xlabel(r'Pulse start time $t_0$ ($\mu$s)'); a.set_ylabel('Gate infidelity $1-F$')
    a.legend(loc='upper left', bbox_to_anchor=(-.02, -.245), ncol=2, handlelength=1.8, columnspacing=1.0, title='Pulse designed for $t_0=0$', title_fontsize=FS - .5, alignment='left')
    a.set_title('Same pulse, started later', loc='left', fontsize=FS + .3)
    fs.panel(a, 'a', x=-.30, y=1.035)

    # ---------------------------------------------------------------- b: 400 start times over 100 ms, three training ranges, two fields
    b = fig.add_axes((.385, bot, .235, hgt)); fs.grid(b); rng = np.random.default_rng(3); striprows = []
    groups = [('1.6 T', [('wide_scan_nominal_N_B1.6_dual', 'points'), ('wide_scan_window_N_B1.6_dual', 'points'), ('validation_composable_N_B1.6_dual', 'dms')]),
              ('1.35 T', [('wide_scan_nominal_N_B1.35_dual', 'points'), ('wide_scan_window_N_B1.35_dual', 'points'), ('validation_composable_N_B1.35_dual', 'dms')])]
    kinds = [('one start time', C['deemph'], 'o'), (r'a 10-$\mu$s window', C['orange'], 's'), ('a 100-ms window', C['blue'], 'D')]
    for gi, (field, files) in enumerate(groups):
        for ki, ((fname, where), (lab, col, mk)) in enumerate(zip(files, kinds)):
            rec = j(fname); pts = rec['points'] if where == 'points' else rec['design_mesh_scan']['points']
            y = np.array([1 - z['worst'] for z in pts]); x0 = gi * 3.7 + ki
            b.plot(x0 + rng.uniform(-.3, .3, len(y)), y, ls='none', marker=mk, ms=1.6, color=fs.tint(col, .55), markeredgewidth=0, rasterized=True)
            b.plot([x0 - .38, x0 + .38], [y.max(), y.max()], color=C['ink'], lw=.9, solid_capstyle='butt')
            striprows += [dict(field=field, training=lab, t0_us=z['t0_us'], fidelity=z['worst']) for z in pts]
    for lab, col, mk in kinds:
        b.plot([], [], ls='none', label=lab, **fs.marker_kw(col, mk, ms=4))
    b.plot([], [], color=C['ink'], lw=.9, label='worst of the 400')
    fs.logy(b, 3e-6, 1.5); b.set_xlim(-.75, 6.45); b.set_xticks([1, 4.7], ['1.6 T, 14 tones', '1.35 T, 14 tones']); b.tick_params(axis='x', length=0)
    fs.threshold(b, 1e-2, '', x=.02)
    b.tick_params(labelleft=False)
    b.legend(loc='upper left', bbox_to_anchor=(-.02, -.165), ncol=2, handletextpad=.3, columnspacing=1.0, title='Pulse designed for', title_fontsize=FS - .5, alignment='left')
    b.set_title('400 start times within 100 ms', loc='left', fontsize=FS + .3)
    fs.panel(b, 'b', x=-.09, y=1.035)

    # ---------------------------------------------------------------- c: composable pulses at the four fields
    c = fig.add_axes((.695, bot, .30, hgt)); fs.grid(c); comprows = []
    c.axvspan(3.5, 4.6, color=C['wash'], lw=0, zorder=0)
    for i, (n, lab, nomn) in enumerate(COMP_CASES):
        v = j(f'validation_{n}'); wd = j(f'wide_scan_{nomn}')
        held = [1 - z['worst'] for z in v['held_out']]; seq2 = seq_of(v, 0.); seq3 = seq_of(v, '0.73,2.38')
        c.plot([i - .27], [1 - wd['worst_point_L2']['worst']], ls='none', **fs.marker_kw(C['deemph'], 'o'))
        c.plot([i - .09, i - .09], [min(held), max(held)], color=C['blue'], lw=2.2, solid_capstyle='round', zorder=2)
        c.plot([i - .09], [float(np.median(held))], ls='none', zorder=3, **fs.marker_kw(C['blue'], 'D', ms=4.2))
        c.plot([i + .09], [1 - seq2['full_worst']], ls='none', **fs.marker_kw(C['orange'], 's'))
        c.plot([i + .27], [1 - seq3['worst']], ls='none', **fs.marker_kw(C['aqua'], '^', ms=5))
        comprows.append(dict(name=n, held_out_min=v['held_out_min'], held_out_median=v['held_out_median'], held_out_max=1 - min(held), scan_min_L1=v['design_mesh_scan']['min'],
                             full_worst_start=v['full_electron'][1]['worst'], two_pulse_full=seq2['full_worst'], three_pulse=seq3['worst'], nominal_worst_wide_scan_L2=wd['worst_point_L2']['worst']))
    c.plot([], [], ls='none', label='nominal pulse, worst start time', **fs.marker_kw(C['deemph'], 'o'))
    c.plot([], [], lw=2.2, label='composable, 48 unseen start times', **fs.marker_kw(C['blue'], 'D', ms=4.2))
    c.plot([], [], ls='none', label='composable, two pulses in a row', **fs.marker_kw(C['orange'], 's'))
    c.plot([], [], ls='none', label='composable, three pulses in a row', **fs.marker_kw(C['aqua'], '^', ms=5))
    fs.logy(c, 3e-6, 1.5); c.set_xlim(-.6, 4.6)
    c.set_xticks(range(len(COMP_CASES)), [lab for _, lab, _ in COMP_CASES]); c.tick_params(axis='x', length=0)
    fs.threshold(c, 1e-2, '1% error', x=.02, ha='left')
    c.text(4.05, 4.2e-6, 'combs only\n0.14 MHz\napart', ha='center', va='bottom', fontsize=FS - 1.1, color=C['mute'], linespacing=1.1)
    c.set_ylabel('Gate infidelity $1-F$')
    hh, ll = c.get_legend_handles_labels()
    c.legend(hh, ll, loc='upper left', bbox_to_anchor=(-.02, -.215), ncol=1, handlelength=1.3)
    c.set_title('Composable pulses at four fields', loc='left', fontsize=FS + .3)
    fs.panel(c, 'c', x=-.24, y=1.035)
    done(fig, 'fig3_composable', pd.DataFrame(comprows), ['start_time_*.json', 'validation_composable_*.json', 'wide_scan_*.json'], main=True)
    pd.DataFrame(scanrows).to_csv(D / 'fig3_composable_scans.csv', index=False); pd.DataFrame(striprows).to_csv(D / 'fig3_composable_strips.csv', index=False)


# =====================================================================================
# FIGURE 4: driving the nucleus through the electron
# =====================================================================================
@figure('fig4')
def fig4():
    op = operator_table(); gains = pd.read_csv(R / 'operator_gains.csv'); slope_exact, slope_analytic = shift_slopes()
    slow = _load(R / 'slow_gate_study_electron_T60.json')
    W, H = fs.FULL, 4.7
    fig = plt.figure(figsize=(W, H))

    # ---------------------------------------------------------------- a: how the electron drives the nucleus
    ra = (.005, .50, .50, .485)
    a = fig.add_axes(ra); a.set_axis_off(); asp = (ra[2] * W) / (ra[3] * H); a.set_ylim(0, 10); a.set_xlim(0, 10 * asp)
    X = 10 * asp
    a.text(.0, 9.95, 'a', fontsize=FS + 2.5, fontweight='bold', va='top', ha='left')
    # electron
    ex, ey = 3.1, 2.25; Ls = 4.6; th = np.deg2rad(19.)
    a.text(ex, 9.55, 'Electron spin', ha='center', va='center', fontsize=FS + .3, fontweight='bold')
    a.text(ex, 8.85, r'follows the RF field ($f\ll\nu_e$)', ha='center', va='center', fontsize=FS - .8, color=C['mute'])
    a.plot([ex, ex], [ey, ey + Ls + .7], color=C['axis'], lw=.5, ls=(0, (2, 2)))
    a.text(ex, ey + Ls + .85, r'$B$', ha='center', va='bottom', fontsize=FS)
    for sg, shade in ((-1, fs.tint(C['ink'], .28)), (1, C['ink'])):
        a.annotate('', xy=(ex + sg * Ls * np.sin(th), ey + Ls * np.cos(th)), xytext=(ex, ey),
                   arrowprops=dict(arrowstyle='-|>', color=shade, lw=1.5, mutation_scale=10, shrinkA=0, shrinkB=0))
    a.add_patch(patches.Arc((ex, ey), 5.6, 5.6, angle=0, theta1=90 - np.rad2deg(th), theta2=90, color=C['mute'], lw=.6))
    a.text(ex + .52, ey + 3.25, r'$\theta$', ha='center', va='center', fontsize=FS, color=C['ink2'])
    a.add_patch(patches.Arc((ex, ey + Ls * np.cos(th)), 2 * Ls * np.sin(th), .55, angle=0, theta1=180, theta2=360, color=C['mute'], lw=.5, ls=(0, (1.5, 1.5))))
    a.annotate('', xy=(ex + 1.75, ey - .55), xytext=(ex - 1.75, ey - .55), arrowprops=dict(arrowstyle='<|-|>', color=C['aqua'], lw=1.3, mutation_scale=8, shrinkA=0, shrinkB=0))
    a.text(ex, ey - 1.1, r'Electron transverse coefficient, $b_e(t)$', ha='center', va='top', fontsize=FS - .5)
    a.text(ex + 1.9, ey + 2.2, r'$\theta(t)=\dfrac{b_e(t)}{\nu_e}$', ha='left', va='center', fontsize=FS)
    # hyperfine link
    nx, ny = X - 3.55, 2.25
    a.annotate('', xy=(nx - 2.05, 5.2), xytext=(ex + 2.5, 5.2), arrowprops=dict(arrowstyle='-|>', color=C['mute'], lw=.8, mutation_scale=8, shrinkA=0, shrinkB=0))
    a.text((ex + 2.5 + nx - 2.05) / 2, 5.45, 'hyperfine\ncoupling', ha='center', va='bottom', fontsize=FS - .8, color=C['mute'], linespacing=1.1)
    # nucleus: the hyperfine field it sees
    a.text(nx, 9.55, 'Field seen by the nucleus', ha='center', va='center', fontsize=FS + .3, fontweight='bold')
    a.text(nx, 8.85, r'hyperfine field of the tilted electron', ha='center', va='center', fontsize=FS - .8, color=C['mute'])
    a.plot([nx, nx], [ny, ny + Ls + .7], color=C['axis'], lw=.5, ls=(0, (2, 2)))
    a.annotate('', xy=(nx, ny + Ls * np.cos(th)), xytext=(nx, ny), arrowprops=dict(arrowstyle='-|>', color=C['ink'], lw=1.5, mutation_scale=10, shrinkA=0, shrinkB=0))
    a.plot([nx - .28, nx + .28], [ny + Ls, ny + Ls], color=C['ink2'], lw=.6)
    a.annotate('', xy=(nx + 1.6, ny - .55), xytext=(nx - 1.6, ny - .55), arrowprops=dict(arrowstyle='<|-|>', color=C['aqua'], lw=1.3, mutation_scale=8, shrinkA=0, shrinkB=0))
    a.text(nx + .42, ny + Ls - .05, r'shorter by $\frac{1}{2}A_z\,(1-\cos\theta)$', ha='left', va='center', fontsize=FS - .7)
    a.text(nx + .42, ny + 2.5, 'every nuclear line\nshifts by', ha='left', va='center', fontsize=FS - .7, color=C['ink2'], linespacing=1.15)
    a.text(nx + .42, ny + 1.25, r'$\Delta f=-\dfrac{A_z\langle b_e^2\rangle}{4\nu_e^2}$', ha='left', va='center', fontsize=FS)
    a.text(nx, ny - 1.1, r'drives the nucleus at the rate $\frac{1}{2}A_t\,\theta(t)$', ha='center', va='top', fontsize=FS - .5)

    # ---------------------------------------------------------------- b: comb shift versus drive power
    b = fig.add_axes((.60, .585, .385, .34)); fs.grid(b)
    om = np.linspace(0, 420, 200)
    b.plot(om, 1e3 * slope_exact * om ** 2 / OMEGA_PER_U ** 2, color=C['ink'], lw=1.2, label='second-order theory')
    b.plot(om, 1e3 * slope_analytic * om ** 2 / OMEGA_PER_U ** 2, color=C['deemph'], lw=1.0, ls=(0, (3, 2)), label=r'$A_z\langle b_e^2\rangle/4\nu_e^2$')
    mk = {('electron', 7): ('o', C['blue']), ('electron', 14): ('s', C['blue']), ('magnetic', 7): ('o', C['orange']), ('magnetic', 14): ('s', C['orange'])}
    for row in op.itertuples():
        if not np.isnan(row.tracked_u2):
            m, col = mk[(row.mechanism, row.tones)]
            b.plot([np.sqrt(row.tracked_u2) * OMEGA_PER_U], [row.tracked_shift_kHz], ls='none', zorder=4, **fs.marker_kw(col, m, ms=5))
    if slow:
        td = slow['tracked_design']
        b.plot([td['rms_electron_rabi_MHz']], [td['adjacent_shift_kHz']], ls='none', zorder=4, **fs.marker_kw(C['blue'], 'D', ms=4.8))
        b.annotate(r'60-$\mu$s gate', xy=(td['rms_electron_rabi_MHz'], td['adjacent_shift_kHz']), xytext=(td['rms_electron_rabi_MHz'] + 22, td['adjacent_shift_kHz'] + 7.5),
                   fontsize=FS - .9, color=C['ink2'], ha='left', va='center', arrowprops=dict(arrowstyle='-', color=C['axis'], lw=.5, shrinkA=1, shrinkB=3))
    b.plot([], [], ls='none', label='RF on the electron', **fs.marker_kw(C['blue'], 'o', ms=5))
    b.plot([], [], ls='none', label='RF magnetic field', **fs.marker_kw(C['orange'], 'o', ms=5))
    b.set_xlabel(r'Electron transverse coefficient, r.m.s. (MHz)'); b.set_ylabel(r'Comb shift $|\Delta f|$ (kHz)'); b.set_xlim(0, 420); b.set_ylim(0, 42)
    b.legend(loc='upper left', handlelength=1.7, borderaxespad=.2)
    b.text(.985, .04, r'circles: 7 tones    squares: 14 tones', transform=b.transAxes, ha='right', va='bottom', fontsize=FS - 1.1, color=C['mute'])
    b.set_title(r'Shift of the comb in the 12-$\mu$s gates', loc='left', fontsize=FS + .3)
    fs.panel(b, 'b', x=-.175, y=1.035)

    # ---------------------------------------------------------------- d (drawn bottom right): strength of the electron-mediated drive
    c = fig.add_axes((.685, .095, .30, .33)); fs.grid(c)                      # panel d of the figure
    for mech, col, lab in (('electron', C['blue'], 'RF on the electron'), ('magnetic', C['orange'], 'RF magnetic field')):
        for s_, sl in ((0, '$g$'), (1, '$e$')):
            g = gains[(gains.mechanism == mech) & (gains.branch == s_)]
            c.fill_between(g.B_T, g.gain_min, g.gain_max, color=fs.tint(col, .2), lw=0, zorder=1.5)
            c.plot(g.B_T, g.gain_mean, color=col, lw=1.2, label=lab if s_ == 0 else None)
            c.text(g.B_T.iloc[-1] + .025, g.gain_mean.iloc[-1], sl, fontsize=FS - .5, va='center', ha='left', color=C['ink2'])
    c.plot([.8, 1.8], [1, 1], color=C['ink'], lw=1.0, ls=(0, (1, 1.6)), label='direct nuclear drive')
    c.axhline(0, color=C['axis'], lw=.6)
    c.set_xlabel('External field $B$ (T)'); c.set_ylabel('Nuclear drive strength\n(relative to direct drive)'); c.set_xlim(.8, 1.92); c.set_ylim(-8.8, 9.6); c.set_xticks([.8, 1.0, 1.2, 1.4, 1.6, 1.8])
    c.legend(loc='lower left', bbox_to_anchor=(-.02, 1.0), ncol=2, columnspacing=1.0, handlelength=1.6, borderaxespad=.2)
    fs.panel(c, 'd', x=-.25, y=1.2)

    # ---------------------------------------------------------------- c (bottom left): what the shift does to the gate
    d = fig.add_axes((.075, .135, .515, .29)); fs.grid(d)                     # panel c of the figure
    ticks = [f'{int(t)} tones' for t in op.tones]; groups = [(0, 1, 'RF acts on the electron'), (2, 3, 'RF magnetic field')]; xx = np.arange(len(op), dtype=float)
    d.plot(xx - .24, 1 - op.linear_projected, ls='none', **fs.marker_kw(C['deemph'], 'o'), label='shift ignored, model without the shift')
    d.plot(xx, 1 - op.linear_full, ls='none', **fs.marker_kw(C['orange'], 's'), label='shift ignored, full 16-level model')
    d.plot(xx + .24, 1 - op.tracked_full, ls='none', **fs.marker_kw(C['blue'], 'D', ms=4.6), label='shift tracked, full 16-level model')
    for i, row in op.iterrows():
        d.plot([i - .24, i], [1 - row.linear_projected, 1 - row.linear_full], color=C['axis'], lw=.9, zorder=1)
    n = len(op)
    if slow:
        i = n; ticks.append('7 tones'); groups.append((i, i, 'RF on the electron'))
        lin = slow['linear_design']; td = slow['tracked_design']
        d.plot([i - .24], [1 - lin['L2_own_model']], ls='none', **fs.marker_kw(C['deemph'], 'o'))
        d.plot([i], [1 - lin['L4'][-1]['fidelity']], ls='none', **fs.marker_kw(C['orange'], 's'))
        d.plot([i + .24], [1 - td['L4'][-1]['fidelity']], ls='none', **fs.marker_kw(C['blue'], 'D', ms=4.6))
        d.plot([i - .24, i], [1 - lin['L2_own_model'], 1 - lin['L4'][-1]['fidelity']], color=C['axis'], lw=.9, zorder=1)
        d.axvspan(i - .5, i + .5, color=C['wash'], lw=0, zorder=0)
        d.text(i, 2.6, r'60-$\mu$s gate', ha='center', va='bottom', fontsize=FS - .6, color=C['ink2'])
        d.text((n - 1) / 2, 2.6, r'12-$\mu$s gates', ha='center', va='bottom', fontsize=FS - .6, color=C['ink2'])
    fs.logy(d, 1e-7, 12); d.set_yticks([1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1]); d.spines['left'].set_bounds(1e-7, 1)
    d.yaxis.set_minor_locator(fs.FixedLocator([m * 10.0 ** k for k in range(-7, 0) for m in range(2, 10)]))
    d.set_xlim(-.6, len(ticks) - .4); d.set_xticks(range(len(ticks)), ticks); d.tick_params(axis='x', length=0, pad=2)
    tr = d.get_xaxis_transform()
    for x0, x1, lab in groups:                                           # second tier of the category axis: the drive mechanism
        d.plot([x0 - .36, x1 + .36], [-.125, -.125], color=C['axis'], lw=.6, transform=tr, clip_on=False)
        d.text((x0 + x1) / 2, -.155, lab, transform=tr, ha='center', va='top', fontsize=FS - .3, color=C['ink2'])
    fs.threshold(d, 1e-2, '1% error', x=.012, ha='left')
    d.set_ylabel('Gate infidelity $1-F$')
    d.legend(loc='lower left', bbox_to_anchor=(-.01, 1.0), ncol=2, columnspacing=1.0, handletextpad=.3, borderaxespad=.2)
    fs.panel(d, 'c', x=-.125, y=1.23)
    done(fig, 'fig4_electron_drive', op.assign(label=op.label.str.replace('\n', ' ')), ['operator_gains.csv', 'validation_nominal_*_B1.6_*.json', 'validation_tracked_*_B1.6_*.json', 'validation_stark_*_B1.6_*.json', 'slow_gate_study_electron_T60.json'], main=True)


# =====================================================================================
# FIGURE 5: calibration tolerance and the tip field
# =====================================================================================
@figure('fig5')
def fig5():
    coeff, rec = comb_coefficients(); law = rec['detuning_infidelity_coefficient']
    cal = pd.read_csv(R / 'calibration_scans_L2.csv') if (R / 'calibration_scans_L2.csv').exists() else None
    tip = pd.read_csv(R / 'tip_field_scans.csv')
    fig = plt.figure(figsize=(fs.FULL, 4.75))
    series = [('nominal_N_B1.6_dual', r'12 $\mu$s, 14 tones', C['orange'], 's', False), ('nominal_nuclear_B1.6_single', r'12 $\mu$s, 7 tones', C['orange'], 'o', True),
              ('robust_N_B1.6_dual_refined', r'robust 48 $\mu$s, 14 tones', C['blue'], 's', False), ('robust_N_B1.6_single_seed1', r'robust 48 $\mu$s, 7 tones', C['blue'], 'o', True)]

    # ---------------------------------------------------------------- d (drawn bottom right): amplitude error
    a = fig.add_axes((.59, .095, .395, .33)); fs.grid(a)                      # panel d of the figure
    if cal is not None:
        for n, lab, col, mk, hollow in series:
            g = cal[(cal.pulse == n) & (cal.axis == 'gain') & (cal.level == 'L2')].sort_values('offset')
            a.plot(g.offset, g.infidelity, lw=1.0, label=lab, **fs.marker_kw(col, mk, ms=3.6, hollow=hollow))
    fs.logy(a, 3e-6, .3); a.set_xlim(-6.3, 6.3)
    a.axvspan(-3, 3, color=C['wash'], lw=0, zorder=0); a.text(0, .2, r'assumed range $\pm3\%$', ha='center', va='top', fontsize=FS - 1.0, color=C['mute'])
    fs.threshold(a, 1e-2, '1% error', x=.5, ha='center')
    a.set_xlabel('Error of the drive amplitude (%)'); a.set_ylabel('Gate infidelity $1-F$')
    a.legend(loc='lower left', bbox_to_anchor=(-.01, 1.0), ncol=2, handlelength=1.8, columnspacing=1.0, borderaxespad=.2)
    fs.panel(a, 'd', x=-.17, y=1.17)

    # ---------------------------------------------------------------- a (top left): every frequency error acts through the comb detuning
    b = fig.add_axes((.075, .585, .385, .33)); fs.grid(b); rowsb = []         # panel a of the figure
    T = 12.; xd = np.logspace(-2.2, 1, 100)
    b.plot(xd, law * (1e-3 * xd * T) ** 2, color=C['ink'], lw=1.0, label=r'$\frac{448}{3}(\delta_{\rm c}T)^2$', zorder=2)
    name = 'nominal_nuclear_B1.6_single'
    sources = [('A_z', 'hyperfine coupling $A_z$', C['blue'], 'o', cal, 1e-3), ('B', 'external field $B$', C['orange'], 's', cal, 1e-3),
               ('B_tip', r'tip field $B_{\rm tip}$', C['aqua'], 'D', tip, 1.), ('tip_angle', r'tip-field angle $\varphi$', C['violet'], '^', tip, 1.)]
    for axis, lab, col, mk, df, _ in sources:
        if df is None:
            continue
        g = df[(df.pulse == name) & (df.axis == axis) & (df.level == 'L2')].copy()
        if 'infidelity' not in g:
            g['infidelity'] = 1 - g.fidelity
        # offsets: calibration file in kHz (A_z) or mT (B); tip file in T (B_tip) or degrees (angle)
        off = g.offset.values * (1e3 if axis == 'B_tip' else 1.)
        det = np.abs(coeff[axis] * off)
        sel = det > 0
        b.plot(det[sel], g.infidelity.values[sel], ls='none', label=lab, **fs.marker_kw(col, mk, ms=4.0))
        rowsb += [dict(source=axis, offset=o, comb_detuning_kHz=d, infidelity=f) for o, d, f in zip(off, coeff[axis] * off, g.infidelity.values)]
    fs.logx(b, 8e-3, 8); fs.logy(b, 3e-6, .3)
    fs.threshold(b, 1e-2, '1% error', x=.015, ha='left')
    b.set_xlabel(r'Detuning of the comb $|\delta_{\rm c}|$ (kHz)'); b.set_ylabel('Gate infidelity $1-F$')
    hh, ll = b.get_legend_handles_labels()
    b.legend(hh[1:] + hh[:1], ll[1:] + ll[:1], loc='lower left', bbox_to_anchor=(-.01, 1.0), ncol=3, handletextpad=.3, columnspacing=.9, borderaxespad=.2, handlelength=1.4)
    b.text(.985, .05, r'12-$\mu$s pulse, 7 tones', transform=b.transAxes, ha='right', va='bottom', fontsize=FS - .9, color=C['mute'])
    fs.panel(b, 'a', x=-.175, y=1.17)

    # ---------------------------------------------------------------- c: sensitivity to the tip field versus its angle
    c = fig.add_axes((.075, .095, .385, .33)); fs.grid(c)
    ang = pd.DataFrame(rec['angle_dependence']); ang = ang[ang.tip_angle_deg > 0]
    p = NOMP; phi = np.deg2rad(np.linspace(.7, 90, 300)); h = 1e-6
    def shift(bt, ph):
        th = np.arctan2(p.g_t * bt * np.sin(ph), p.g_z * (1.6 + bt * np.cos(ph)))
        return -(p.A_z / 2) * (1 - np.cos(th))
    slope = np.abs((shift(p.B_tip + h, phi) - shift(p.B_tip - h, phi)) / (2 * h))            # MHz/T = kHz/mT
    c.plot(np.rad2deg(phi), slope, color=C['ink'], lw=1.0, label='tilt formula')
    c.plot(ang.tip_angle_deg, np.abs(ang.dnu_dBtip_kHz_per_mT_exact_mean), ls='none', label='16-level model', **fs.marker_kw(C['aqua'], 'D', ms=4.2))
    c.axhline(abs(coeff['B']), color=C['orange'], lw=1.0, ls=(0, (4, 2.5)))
    c.text(1.08, abs(coeff['B']) * 1.25, r'external field: 2.4 kHz mT$^{-1}$', ha='left', va='bottom', fontsize=FS - .9, color=C['ink2'])
    nomv = float(np.abs(ang[np.isclose(ang.tip_angle_deg, 5.)].dnu_dBtip_kHz_per_mT_exact_mean.iloc[0]))
    c.annotate(f'this work\n$\\varphi=5^\\circ$: {nomv:.2f} kHz mT$^{{-1}}$', xy=(5., nomv), xytext=(9.5, .012), fontsize=FS - .9, color=C['ink2'], ha='left', va='center', linespacing=1.15,
               arrowprops=dict(arrowstyle='-', color=C['axis'], lw=.6, shrinkA=1, shrinkB=3))
    fs.logx(c, .9, 100); fs.logy(c, 2e-3, 40); c.set_xticks([1, 2, 5, 10, 20, 50, 90], ['1', '2', '5', '10', '20', '50', '90'])
    c.set_xlabel(r'Angle of the tip field to the external field, $\varphi$ (degrees)'); c.set_ylabel('Comb shift per mT of\ntip field (kHz mT$^{-1}$)')
    c.legend(loc='lower left', bbox_to_anchor=(-.01, 1.0), ncol=2, handlelength=1.6, columnspacing=1.0, borderaxespad=.2)
    fs.panel(c, 'c', x=-.175, y=1.1)

    # ---------------------------------------------------------------- b (top right): unchanged pulses when the tip field changes
    d = fig.add_axes((.59, .585, .395, .33)); fs.grid(d)                      # panel b of the figure
    dsel = [('nominal_N_B1.6_dual', 'L2', r'12 $\mu$s, 14 tones', C['orange'], 's', False), ('tracked_electron_B1.6_single', 'L4', r'12 $\mu$s, driven through the electron', C['aqua'], 'D', False),
            ('robust_N_B1.6_dual_refined', 'L2', r'robust 48 $\mu$s, 14 tones', C['blue'], 's', False)]
    for n, lev, lab, col, mk, hollow in dsel:
        g = tip[(tip.pulse == n) & (tip.axis == 'B_tip') & (tip.level == lev)].sort_values('offset')
        d.plot(1e3 * g.offset, 1 - g.fidelity, lw=1.0, label=lab, **fs.marker_kw(col, mk, ms=3.6, hollow=hollow))
    fs.logy(d, 3e-6, .3); d.set_xlim(-21, 21)
    d.axvspan(-2, 2, color=C['wash'], lw=0, zorder=0); d.text(0, 4.2e-6, r'$\pm$2 mT', ha='center', va='bottom', fontsize=FS - 1.0, color=C['mute'])
    fs.threshold(d, 1e-2, '1% error', x=.985)
    d.set_xlabel(r'Change of the tip field $\delta B_{\rm tip}$ (mT)'); d.set_ylabel('Gate infidelity $1-F$')
    d.legend(loc='lower left', bbox_to_anchor=(-.01, 1.0), ncol=2, handlelength=1.8, columnspacing=1.0, borderaxespad=.2)
    fs.panel(d, 'b', x=-.17, y=1.17)
    done(fig, 'fig5_calibration', pd.DataFrame(rowsb), ['calibration_scans_L2.csv', 'tip_field_scans.csv', 'tip_field_sensitivity.json'], main=True)
    if cal is not None:
        cal.to_csv(D / 'fig5_calibration_scans.csv', index=False)
    tip.to_csv(D / 'fig5_calibration_tip_scans.csv', index=False)


# =====================================================================================
# FIGURE 6: electron switching and the error budget
# =====================================================================================
@figure('fig6')
def fig6():
    noise = pd.read_csv(R / 'prepared_telegraph.csv'); req = pd.read_csv(R / 'polarization_requirement_map.csv'); rr = pd.read_csv(R / 'operating_requirements.csv')
    row = rr.query('B_T==1.6 and T_us==12').iloc[0]; pt = float(row.p_thermal_04K); pe_req = float(row.p_exc_sufficient)
    fig = plt.figure(figsize=(fs.FULL, 4.75))
    # ---------------------------------------------------------------- a: Monte Carlo infidelity versus correlation time
    a = fig.add_axes((.075, .60, .36, .33)); fs.grid(a)
    styles = [(C['orange'], 's', r'$p_e=0.17$ (thermal, 0.4 K)'), (C['blue'], 'o', r'$p_e=10^{-4}$'), (C['aqua'], 'D', r'$p_e=10^{-5}$')]
    for (pe, g), (col, mk, lab) in zip(noise.groupby('p_exc', sort=False), styles):
        a.plot(g.tau_c_us, 1 - g.fidelity, lw=1.1, label=lab, **fs.marker_kw(col, mk, ms=4.2))
    fs.logx(a, .05, 2e4); fs.logy(a, 1e-6, 3)
    a.axvline(.1, color=C['deemph'], lw=.6, zorder=1); a.text(.125, 1.6e-6, 'reported electron\nlifetime, 100 ns', fontsize=FS - 1.0, color=C['mute'], va='bottom', ha='left', linespacing=1.1)
    fs.threshold(a, 1e-2, '1% error', x=.985)
    a.set_xlabel(r'Electron correlation time $\tau_c$ ($\mu$s)'); a.set_ylabel('Gate infidelity $1-F$')
    a.legend(loc='lower left', bbox_to_anchor=(-.01, 1.0), ncol=3, handlelength=1.6, columnspacing=1.0, borderaxespad=.2)
    fs.panel(a, 'a', x=-.185, y=1.1)
    # ---------------------------------------------------------------- b: sufficient polarisation bound
    b = fig.add_axes((.555, .60, .36, .33)); fs.grid(b)
    for T, col, lab in ((12., C['blue'], r'12 $\mu$s'), (48., C['aqua'], r'48 $\mu$s'), (250., C['violet'], r'250 $\mu$s')):
        g = req[np.isclose(req.T_us, T) & (req.p_exc_sufficient <= .5)]
        b.plot(g.tau_c_us, g.p_exc_sufficient, color=col, lw=1.2, label=lab)
    b.axhline(pt, color=C['orange'], lw=1.0, ls=(0, (4, 2.5))); b.text(1.3e-4, pt * .62, 'thermal, 0.4 K', ha='left', va='top', fontsize=FS - .9, color=C['ink2'])
    b.axvline(.1, color=C['deemph'], lw=.6, zorder=1)
    b.plot([.1], [pe_req], ls='none', zorder=5, **fs.marker_kw(C['blue'], 'o', ms=5))
    b.annotate(f'$p_e\\leq{pe_req * 1e5:.1f}\\times10^{{-5}}$', xy=(.1, pe_req), xytext=(1.2e-3, 2.5e-3), fontsize=FS - .6, ha='center', va='bottom',
               arrowprops=dict(arrowstyle='-', color=C['axis'], lw=.6, shrinkA=1, shrinkB=3))
    fs.logx(b, 1e-4, 1e4); fs.logy(b, 1e-8, .8)
    b.set_xlabel(r'Electron correlation time $\tau_c$ ($\mu$s)'); b.set_ylabel('Largest allowed excited\nfraction $p_e$')
    b.legend(loc='lower left', bbox_to_anchor=(-.01, 1.0), ncol=3, handlelength=1.6, columnspacing=1.0, borderaxespad=.2, title='Gate duration', title_fontsize=FS - .5, alignment='left')

    def pe_to_T(pe):
        return NU16 * K_PER_MHZ / np.log((1 - pe) / pe) * 1e3

    def T_to_pe(T):
        with np.errstate(divide='ignore', over='ignore'):
            return 1 / (1 + np.exp(NU16 * K_PER_MHZ / (np.asarray(T) / 1e3)))
    sec = b.secondary_yaxis('right', functions=(lambda p: pe_to_T(np.clip(p, 1e-12, .499999)), T_to_pe))
    sec.set_ylabel('Same quantity as an electron\ntemperature at 1.6 T (mK)', fontsize=FS)
    sec.yaxis.set_major_locator(fs.FixedLocator([40, 50, 60, 70, 80, 100, 150, 200, 300])); sec.yaxis.set_major_formatter(fs.FuncFormatter(lambda v, _: f'{v:g}'))
    sec.yaxis.set_minor_locator(fs.FixedLocator([])); sec.tick_params(labelsize=FS - .6, color=C['axis']); sec.spines['right'].set_visible(True); sec.spines['right'].set_color(C['axis']); sec.spines['right'].set_linewidth(.6)
    fs.panel(b, 'b', x=-.235, y=1.1)
    # ---------------------------------------------------------------- c: separate diagnostic comparisons
    eb = error_budget()
    order = ['relaxation', 'design', 'start', 'tipnoise', 'transfer', 'shift', 'calibration', 'switching']
    eb = eb.set_index('key').reindex([k for k in order if k in set(eb.key)]).reset_index()
    c = fig.add_axes((.33, .085, .585, .385)); fs.grid(c, axis='x')
    for i, r in enumerate(eb.itertuples()):
        y = len(eb) - 1 - i
        if not np.isnan(r.before):
            c.plot([r.after, r.before], [y, y], color=C['axis'], lw=1.0, zorder=1, solid_capstyle='butt')
            c.plot([r.before], [y], ls='none', zorder=3, **fs.marker_kw(C['orange'], 's', ms=5))
            c.text(r.before * 1.45, y, r.before_note, ha='left', va='center', fontsize=FS - 1.0, color=C['mute'], zorder=2.5, bbox=dict(facecolor=C['surface'], edgecolor='none', pad=.6))
        c.plot([r.after], [y], ls='none', zorder=3, **fs.marker_kw(C['blue'], 'o', ms=5))
        # The relaxation row has only one point. Place its explanatory label
        # to the right so it cannot cover the category label at the left edge.
        after_x = r.after * 1.45 if np.isnan(r.before) else r.after / 1.45
        after_ha = 'left' if np.isnan(r.before) else 'right'
        c.text(after_x, y, r.after_note, ha=after_ha, va='center', fontsize=FS - 1.0, color=C['mute'], zorder=2.5, bbox=dict(facecolor=C['surface'], edgecolor='none', pad=.6))
    c.set_yticks(range(len(eb)), list(eb.label)[::-1]); c.tick_params(axis='y', length=0, labelsize=FS, labelcolor=C['ink'])
    fs.logx(c, 1e-7, 30); c.set_ylim(-.6, len(eb) - .4); c.spines['left'].set_visible(False)
    c.set_xticks([10.0 ** k for k in range(-7, 1)]); c.spines['bottom'].set_bounds(1e-7, 1)
    c.xaxis.set_minor_locator(fs.FixedLocator([m * 10.0 ** k for k in range(-7, 0) for m in range(2, 10)]))        # an infidelity cannot exceed 1; the space to the right holds labels
    c.axvline(1e-2, color=C['mute'], lw=.7, ls=(0, (4, 2.5)), zorder=1.5); c.text(1e-2, len(eb) - .42, '1% error', ha='center', va='bottom', fontsize=FS - .8, color=C['mute'])
    c.set_xlabel(r'Infidelity at 1.6 T; durations and references as labelled')
    c.plot([], [], ls='none', label='first condition (see labels)', **fs.marker_kw(C['orange'], 's', ms=5))
    c.plot([], [], ls='none', label='comparison condition (see labels)', **fs.marker_kw(C['blue'], 'o', ms=5))
    c.legend(loc='lower left', bbox_to_anchor=(-.52, 1.035), ncol=2, columnspacing=1.4, handletextpad=.3, borderaxespad=0)
    fig.text(.005, .535, 'c', fontsize=FS + 2.5, fontweight='bold', va='bottom', ha='left')
    done(fig, 'fig6_electron_budget', eb, ['prepared_telegraph.csv', 'polarization_requirement_map.csv', 'operating_requirements.csv', 'relaxation_channel.csv', 'tip_field_noise.csv', 'validation_*.json'], main=True)
    noise.to_csv(D / 'fig6_electron_budget_telegraph.csv', index=False); req.to_csv(D / 'fig6_electron_budget_requirement_map.csv', index=False)


# =====================================================================================
# SUPPLEMENTARY FIGURES (existing analyses, redrawn)
# =====================================================================================
def _ax(w=fs.SINGLE, h=2.45, **kw):
    fig, a = plt.subplots(figsize=(w, h), layout='constrained', **kw)
    return fig, a


@figure('sfig_source_uncertainty')
def sfig_source_uncertainty():
    unc = pd.read_csv(R / 'source_uncertainty_intervals.csv'); unc = unc[unc.sigma_k47_MHz > 1].reset_index(drop=True)
    fig, a = _ax(w=fs.WIDE * .8, h=1.35); fs.grid(a, 'x'); labels = []
    for i, row in unc.iterrows():
        bulk = row.source_gamma == 'bulk_coefficient'; col = C['blue'] if bulk else C['orange']
        labels.append('retained nominal nuclear $g$ factor' if bulk else 'nuclear $g$ factor of the single-atom fit')
        a.plot([row.B_lower_T, row.B_upper_T], [i, i], color=col, lw=2.0, solid_capstyle='round')
        a.plot([row.B_r1_T], [i], ls='none', **fs.marker_kw(col, 'o' if bulk else 's', ms=5.5))
    a.set_yticks(range(len(unc)), labels); a.invert_yaxis(); a.tick_params(axis='y', length=0); a.spines['left'].set_visible(False)
    a.set_xlabel('Field of the first maximum of the comb separation (T)'); a.set_xlim(.5, 1.4); a.set_ylim(len(unc) - .5, -.5)
    done(fig, 'sfig_source_uncertainty', unc, ['source_uncertainty_intervals.csv'])


@figure('sfig_spectral_sensitivity')
def sfig_spectral_sensitivity():
    spec = pd.read_csv(R / 'field_spectrum_new.csv'); efg = pd.read_csv(R / 'efg_spectral_stress.csv')
    fig, (a, b) = plt.subplots(1, 2, figsize=(fs.FULL, 2.5), layout='constrained', sharey=True)
    labs = {'anisotropic': 'nominal ($g_t=1.67$)', 'isotropic': r'isotropic $g$ ($g_t=g_z=0.56$)', 'surface_gamma': r'single-atom fit, $|g_N|=0.37$'}
    for (sc, g), col, ls in zip(spec.groupby('scenario', sort=False), (C['blue'], C['orange'], C['aqua']), ('-', (0, (4, 2)), (0, (1, 1.5)))):
        a.plot(g.B_T, g.inter_MHz, color=col, ls=ls, lw=1.2, label=labs.get(sc, sc))
    for (eta, tilt), col, ls in zip([(0, 0), (.5, 0), (0, 15), (.2, 15)], (C['blue'], C['orange'], C['aqua'], C['violet']), ('-', (0, (4, 2)), (0, (1, 1.5)), (0, (4, 1.5, 1, 1.5)))):
        g = efg[np.isclose(efg.eta, eta) & np.isclose(efg.tilt_deg, tilt)]
        b.plot(g.B_T, g.inter_MHz, color=col, ls=ls, lw=1.2, label=rf'$\eta={eta:g}$, tilt ${tilt:g}^\circ$')
    for ax, t, lt in ((a, 'a', 'Parameter hypotheses'), (b, 'b', 'Non-axial or tilted field gradient')):
        fs.grid(ax)
        for bv in (1.03, 1.35, 1.6, 1.714):
            ax.axvline(bv, color=C['deemph'], lw=.5, zorder=1)
        ax.set_xlabel('External field $B$ (T)'); ax.set_ylim(0, 1.9); ax.legend(loc='lower left', bbox_to_anchor=(-.01, 1.0), ncol=2, columnspacing=1.0, borderaxespad=.2, handlelength=1.8)
        fs.panel(ax, t, x=-.16 if t == 'a' else -.06, y=1.2)
    a.set_ylabel('Distance between\nthe two combs (MHz)')
    done(fig, 'sfig_spectral_sensitivity', spec, ['field_spectrum_new.csv', 'efg_spectral_stress.csv'])
    efg.to_csv(D / 'sfig_spectral_sensitivity_efg.csv', index=False)


@figure('sfig_frame_tracking')
def sfig_frame_tracking():
    fr = pd.read_csv(R / 'phase_tracking_populations.csv'); fig, a = _ax(w=fs.WIDE * .8, h=2.3); fs.grid(a)
    a.plot(fr.idle_us * 1e3, fr.untracked_population_distance, color=C['orange'], lw=1.0, label='tone phases restarted after the idle time')
    a.plot(fr.idle_us * 1e3, fr.tracked_population_distance, color=C['blue'], lw=1.6, label='tone phases tracked continuously')
    a.set_xlabel('Inserted idle time (ns)'); a.set_ylabel('Difference of the final populations\nbetween the two electron states')
    a.legend(loc='lower left', bbox_to_anchor=(-.01, 1.0), ncol=1, borderaxespad=.2)
    done(fig, 'sfig_frame_tracking', fr, ['phase_tracking_populations.csv'])


@figure('sfig_composite_baseline')
def sfig_composite_baseline():
    bb = pd.read_csv(R / 'analytic_composite_baseline.csv'); pos = bb[bb.gain_error > 0]; fig, a = _ax(w=fs.WIDE * .7, h=2.3); fs.grid(a)
    for key, col, lab, ls in (('plain_infidelity', C['orange'], 'single rotation', '-'), ('BB1_infidelity', C['blue'], r'ideal BB1 sequence (9$\times$ the rotation area)', (0, (4, 2)))):
        g = pos[pos[key] > 2e-14]; a.plot(100 * g.gain_error, g[key], color=col, ls=ls, label=lab)
    a.set_xscale('log'); fs.logy(a, 1e-14, 1); a.yaxis.set_major_locator(fs.LogLocator(base=100, numticks=9)); a.yaxis.set_minor_locator(plt.NullLocator())
    a.set_xlabel('Systematic amplitude error (%)'); a.set_ylabel('Infidelity $1-F$'); a.legend(loc='lower left', bbox_to_anchor=(-.01, 1.0), ncol=1, borderaxespad=.2)
    done(fig, 'sfig_composite_baseline', bb, ['analytic_composite_baseline.csv'])


@figure('sfig_convergence')
def sfig_convergence():
    con = []
    cases = [('nominal_N_B1.6_dual', 'direct drive, 14 tones'), ('nominal_electron_B1.6_single', 'through the electron, shift ignored'), ('nominal_magnetic_B1.6_single', 'RF magnetic field, shift ignored'),
             ('tracked_electron_B1.6_single', 'through the electron, tracked'), ('tracked_magnetic_B1.6_single', 'RF magnetic field, tracked')]
    for n, lab in cases:
        v = _load(R / f'validation_{n}.json')
        if v:
            con += [dict(name=n, label=lab, dt_ps=r_['dt_us'] * 1e6, fidelity=r_['worst']) for r_ in v['full_electron']]
    cv = pd.DataFrame(con); fig, a = _ax(w=fs.WIDE * .75, h=2.5); fs.grid(a)
    for (n, g), col, mk in zip(cv.groupby('name', sort=False), (C['blue'], C['orange'], C['aqua'], C['violet'], C['magenta']), fs.MARKERS):
        g = g.sort_values('dt_ps'); ref = g.fidelity.iloc[0]; gg = g.iloc[1:]
        a.plot(gg.dt_ps, np.maximum(np.abs(gg.fidelity - ref), 1e-14), lw=1.0, label=g.label.iloc[0], **fs.marker_kw(col, mk, ms=4.2))
    a.set_xscale('log'); a.set_yscale('log'); a.yaxis.set_minor_formatter(fs.NullFormatter())
    a.xaxis.set_major_locator(fs.FixedLocator([12.5, 25, 50, 100, 200])); a.xaxis.set_major_formatter(fs.FuncFormatter(lambda v, _: f'{v:g}')); a.xaxis.set_minor_formatter(fs.NullFormatter())
    a.set_xlabel('Time step of the 16-level propagation (ps)'); a.set_ylabel('Change of the fidelity relative\nto the finest step')
    a.legend(loc='lower left', bbox_to_anchor=(-.01, 1.0), ncol=2, columnspacing=1.0, borderaxespad=.2)
    done(fig, 'sfig_convergence', cv, ['validation_nominal_*_B1.6*.json', 'validation_tracked_*_B1.6*.json'])


@figure('sfig_tracking_convergence')
def sfig_tracking_convergence():
    trk = []
    for mech, act, lab in (('electron', 'single', 'RF on the electron, 7 tones'), ('electron', 'dual', 'RF on the electron, 14 tones'), ('magnetic', 'single', 'RF magnetic field, 7 tones'), ('magnetic', 'dual', 'RF magnetic field, 14 tones')):
        rec = _load(R / f'tracked_{mech}_B1.6_{act}.json')
        if rec:
            trk += [dict(label=lab, stage=e['stage'], used_kHz=np.mean(e['offsets_kHz']), updated_kHz=np.mean(e.get('updated_offsets_kHz', e['offsets_kHz'])), u2=e['mean_u2_MHz2']) for e in rec['log'] if 'offsets_kHz' in e]
    tk = pd.DataFrame(trk); fig, a = _ax(w=fs.WIDE * .7, h=2.3); fs.grid(a)
    for (lab, g), col, mk in zip(tk.groupby('label', sort=False), (C['blue'], C['blue'], C['orange'], C['orange']), ('o', 's', 'o', 's')):
        a.plot(range(len(g)), -g.updated_kHz, lw=1.0, label=lab, **fs.marker_kw(col, mk, ms=4.4))
    a.set_xlabel('Round of the tracking procedure'); a.set_ylabel(r'Predicted comb shift $|\Delta f|$ (kHz)'); a.xaxis.set_major_locator(fs.FixedLocator(range(4)))
    a.legend(loc='lower left', bbox_to_anchor=(-.01, 1.0), ncol=2, columnspacing=1.0, borderaxespad=.2)
    done(fig, 'sfig_tracking_convergence', tk, ['tracked_*_B1.6_*.json'])


SCAN_SPECS = [('nominal_N_B1.35_dual', '1.35 T, 14 tones', 'orange', 's'), ('nominal_N_B1.6_dual', '1.6 T, 14 tones', 'blue', 'o'), ('nominal_nuclear_B1.6_single', '1.6 T, 7 tones', 'aqua', 'D'),
              ('nominal_N_B1.03_dual', '1.03 T, 14 tones', 'violet', '^'), ('nominal_N_B1.714_dual', '1.714 T, 14 tones', 'magenta', 'v'),
              ('tracked_electron_B1.6_single', '1.6 T, 7 tones, through the electron (tracked)', 'green', 'P'), ('robust_N_B1.6_dual_refined', r'1.6 T, 14 tones, robust 48 $\mu$s', 'yellow', 'X')]


@figure('sfig_start_time_scans')
def sfig_start_time_scans():
    fig, a = _ax(w=fs.WIDE, h=2.9); fs.grid(a); rows = []
    for n, lab, col, mk in SCAN_SPECS:
        sc = _load(R / f'start_time_{n}.json')
        if not sc:
            continue
        g = sorted(sc['scan'], key=lambda z: z['t0_us'])
        a.plot([z['t0_us'] for z in g], np.maximum([1 - z['worst'] for z in g], 1e-7), lw=.9, label=lab, **fs.marker_kw(C[col], mk, ms=3.6))
        rows += [dict(pulse=n, t0_us=z['t0_us'], worst=z['worst']) for z in g]
    fs.logy(a, 5e-8, 2); fs.threshold(a, 1e-2, '1% error', x=.985)
    a.set_xlabel(r'Pulse start time $t_0$ ($\mu$s)'); a.set_ylabel('Gate infidelity $1-F$'); a.set_xlim(-.3, 10.3)
    a.legend(loc='lower left', bbox_to_anchor=(-.01, 1.0), ncol=2, columnspacing=1.0, borderaxespad=.2)
    done(fig, 'sfig_start_time_scans', pd.DataFrame(rows), ['start_time_*.json'])


@figure('sfig_wide_scan')
def sfig_wide_scan():
    fig, axs = plt.subplots(2, 1, figsize=(fs.WIDE, 4.0), layout='constrained', sharex=True); rows = []
    for a_, (nomn, winn, compn, ttl) in zip(axs, [('nominal_N_B1.6_dual', 'window_N_B1.6_dual', 'composable_N_B1.6_dual', '1.6 T, 14 tones'), ('nominal_N_B1.35_dual', 'window_N_B1.35_dual', 'composable_N_B1.35_dual', '1.35 T, 14 tones')]):
        fs.grid(a_)
        for name_, lab_, col_, mk_ in ((nomn, 'designed for one start time', C['deemph'], 'o'), (winn, r'designed for a 10-$\mu$s window', C['orange'], 's'), (compn, 'designed for a 100-ms window (composable)', C['blue'], 'D')):
            rec = _load(R / f'wide_scan_{name_}.json') or _load(R / f'validation_{name_}.json')
            if not rec:
                continue
            pts = rec['points'] if 'points' in rec else rec['design_mesh_scan']['points']
            t = np.array([z['t0_us'] for z in pts]) / 1e3; fv = np.maximum([1 - z['worst'] for z in pts], 1e-7)
            a_.plot(t, fv, ls='none', marker=mk_, ms=2.4, color=col_, alpha=.7, markeredgewidth=0, label=lab_, rasterized=True)
            a_.axhline(fv.max(), color=col_, lw=.8)
            rows += [dict(pulse=name_, t0_us=z['t0_us'], worst=z['worst']) for z in pts]
        fs.logy(a_, 1e-6, 2); a_.set_ylabel('Gate infidelity $1-F$'); a_.set_title(ttl, loc='left', fontsize=FS + .3)
    hh, ll = axs[0].get_legend_handles_labels()
    lg = axs[0].legend(hh, ll, loc='lower left', bbox_to_anchor=(-.01, 1.14), ncol=3, columnspacing=1.0, borderaxespad=.2, handletextpad=.2, markerscale=1.8)
    for h_ in lg.legend_handles:
        h_.set_alpha(1)
    axs[1].set_xlabel(r'Pulse start time $t_0$ (ms)'); fs.panel(axs[0], 'a', x=-.1, y=1.08); fs.panel(axs[1], 'b', x=-.1, y=1.02)
    done(fig, 'sfig_wide_scan', pd.DataFrame(rows), ['wide_scan_*.json', 'validation_composable_*.json'])


@figure('sfig_optimization_histories')
def sfig_optimization_histories():
    fig, a = _ax(w=fs.WIDE * .7, h=2.3); fs.grid(a); hist = []
    for k, s_ in enumerate((1, 2, 3)):
        n = f'robust_N_B1.6_dual_seed{s_}'; h = pd.DataFrame(j(n)['history']); h['name'] = n; hist.append(h)
        a.plot(h.evaluation, 1 - h.worst, color=(C['blue'], C['orange'], C['aqua'])[k], ls=('-', (0, (4, 2)), (0, (1, 1.5)))[k], lw=1.1, label=f'independent start {s_}')
    a.set_yscale('log'); a.yaxis.set_minor_formatter(fs.NullFormatter())
    a.set_xlabel('Objective and gradient evaluations'); a.set_ylabel('Worst infidelity over the\ntraining ensemble'); a.legend(loc='upper right')
    done(fig, 'sfig_optimization_histories', pd.concat(hist, ignore_index=True), [f'robust_N_B1.6_dual_seed{s_}.json' for s_ in (1, 2, 3)])


@figure('sfig_robust_envelopes')
def sfig_robust_envelopes():
    from matplotlib.colors import LinearSegmentedColormap
    name = 'robust_N_B1.6_dual_refined'; pr, x, _ = load_pulse(ROOT, name); env = envelope_function(pr, x); tt = np.linspace(0, pr.T, 601); aa = env(tt)
    order = np.argsort(pr.freq); fig, a = plt.subplots(figsize=(fs.WIDE, 3.0), layout='constrained')
    cmap = LinearSegmentedColormap.from_list('blues', ['#ffffff'] + fs.BLUES)
    im = a.pcolormesh(tt, np.arange(pr.J), 1000 * np.abs(aa[:, order].T), shading='nearest', cmap=cmap, vmin=0, vmax=50, rasterized=True)
    a.set_yticks(np.arange(pr.J), [f'{pr.freq[k]:.2f}  {"e" if k >= 7 else "g"}' for k in order]); a.tick_params(axis='y', length=0, labelsize=FS - .8)
    a.set_ylabel('Tone frequency (MHz) and electron state'); a.set_xlabel(r'Time ($\mu$s)')
    for sp in ('left', 'bottom'):
        a.spines[sp].set_visible(False)
    cb = fig.colorbar(im, ax=a, pad=.02); cb.set_label(r'Envelope magnitude $|a_j|$ (kHz)'); cb.outline.set_visible(False)
    data = pd.concat([pd.DataFrame({'time_us': tt}), pd.DataFrame(1000 * np.abs(aa), columns=[f'tone_{i}_kHz' for i in range(pr.J)])], axis=1)
    done(fig, 'sfig_robust_envelopes', data, [name + '.json', 'pulses/' + name + '.npz'])


@figure('sfig_dephasing')
def sfig_dephasing():
    nz = pd.read_csv(R / 'prepared_dephasing.csv'); fig, a = _ax(w=fs.WIDE * .7, h=2.4); fs.grid(a)
    for kind, col, lab, mk in (('magnetic', C['blue'], r'magnetic noise, $L\propto I_z$', 'o'), ('quadrupolar', C['orange'], r'field-gradient noise, $L\propto I_z^2$', 's')):
        g = nz[nz.kind == kind]; a.plot(g.Tnoise_us / 1000, 1 - g.fidelity, lw=1.0, label=lab, **fs.marker_kw(col, mk, ms=4.6))
    a.set_xscale('log'); fs.logy(a, 5e-5, 1); fs.threshold(a, 1e-2, '1% error', x=.985)
    a.set_xlabel('Dephasing time (ms)'); a.set_ylabel('Gate infidelity $1-F$'); a.legend(loc='lower left', bbox_to_anchor=(-.01, 1.0), ncol=1, borderaxespad=.2)
    done(fig, 'sfig_dephasing', nz, ['prepared_dephasing.csv'])


@figure('sfig_dimension_transfer')
def sfig_dimension_transfer():
    dims = pd.read_csv(R / 'dimension_transfer.csv'); fig, a = _ax(w=fs.SINGLE * .85, h=2.1); fs.grid(a)
    a.plot(dims.d, 1 - dims.physical_fidelity, lw=1.0, **fs.marker_kw(C['blue'], 'o', ms=5))
    a.set_xticks(dims.d); fs.logy(a, 3e-6, 5e-4); a.set_xlabel('Number of nuclear levels $d$'); a.set_ylabel('Gate infidelity $1-F$')
    done(fig, 'sfig_dimension_transfer', dims, ['dimension_transfer.csv'])


# =====================================================================================
# SUPPLEMENTARY FIGURES (analyses added in the revision)
# =====================================================================================
@figure('sfig_tones')
def sfig_tones():
    tn = _load(R / 'tone_number_study.json')
    if not tn:
        return
    sub = pd.DataFrame(tn['subsets']); six = sub[sub.n_tones == 6].copy(); freqs = tn['all_carriers_MHz']
    six['missing'] = six.missing_links.apply(lambda z: z[0]); six = six.sort_values('missing')
    fig, a = _ax(w=fs.WIDE * .8, h=2.3); fs.grid(a)
    a.plot(six.missing, six.L2_fidelity, ls='none', label='optimized six-tone pulse (L2)', **fs.marker_kw(C['blue'], 'o', ms=5.5))
    a.plot(six.missing, six.block_bound, ls='none', label='limit when the transition is not driven', zorder=5, **fs.marker_kw(C['ink'], '_', ms=13))
    a.set_xticks(range(7), [f'{freqs[k]:.1f}' for k in range(7)]); a.set_ylim(0, .75); a.set_xlim(-.5, 6.5)
    a.set_xlabel('Frequency of the tone that is left out (MHz)'); a.set_ylabel('Gate fidelity $F$')
    a.legend(loc='lower left', bbox_to_anchor=(-.01, 1.0), ncol=2, columnspacing=1.2, borderaxespad=.2)
    done(fig, 'sfig_tones', six.drop(columns=['carriers_MHz']), ['tone_number_study.json'])


@figure('sfig_tip')
def sfig_tip():
    coeff, rec = comb_coefficients(); law = rec['detuning_infidelity_coefficient']; tip = pd.read_csv(R / 'tip_field_scans.csv')
    fig = plt.figure(figsize=(fs.FULL, 2.75))
    # a: static shift against the magnitude of the tip field
    a = fig.add_axes((.07, .2, .24, .58)); fs.grid(a); mag = pd.DataFrame(rec['magnitude_dependence'])
    bt = np.linspace(0, .3, 200); p = NOMP; phi = np.deg2rad(p.tip_angle)
    th = np.arctan2(p.g_t * bt * np.sin(phi), p.g_z * (1.6 + bt * np.cos(phi)))
    a.plot(1e3 * bt, 1e3 * (p.A_z / 2) * (1 - np.cos(th)), color=C['ink'], lw=1.0, label='tilt formula')
    a.plot(mag.B_tip_mT, -mag.static_shift_kHz_exact, ls='none', label='16-level model', **fs.marker_kw(C['aqua'], 'D', ms=4.4))
    a.set_xlabel(r'Tip field $B_{\rm tip}$ (mT)'); a.set_ylabel('Downward shift of the combs (kHz)'); a.set_xlim(0, 310); a.set_ylim(0, 60)
    a.legend(loc='upper left', borderaxespad=.4); fs.panel(a, 'a', x=-.24, y=1.22)
    # b: unchanged pulses against a change of the tip-field angle
    b = fig.add_axes((.405, .2, .24, .58)); fs.grid(b)
    sel = [('nominal_N_B1.6_dual', 'L2', r'12 $\mu$s, 14 tones', C['orange'], 's'), ('tracked_electron_B1.6_single', 'L4', r'12 $\mu$s, through the electron', C['aqua'], 'D'),
           ('robust_N_B1.6_dual_refined', 'L2', r'robust 48 $\mu$s, 14 tones', C['blue'], 'o')]
    for n, lev, lab, col, mk in sel:
        g = tip[(tip.pulse == n) & (tip.axis == 'tip_angle') & (tip.level == lev)].sort_values('offset')
        b.plot(g.offset, 1 - g.fidelity, lw=1.0, label=lab, **fs.marker_kw(col, mk, ms=3.6))
    fs.logy(b, 1e-5, .5); b.set_xlim(-2.1, 2.1); fs.threshold(b, 1e-2, '1% error', x=.5, ha='center')
    b.set_xlabel(r'Change of the tip-field angle $\delta\varphi$ (degrees)'); b.set_ylabel('Gate infidelity $1-F$')
    b.legend(loc='lower left', bbox_to_anchor=(-.2, 1.0), ncol=2, columnspacing=1.0, borderaxespad=.2, handlelength=1.6); fs.panel(b, 'b', x=-.27, y=1.22)
    # c: pulses optimized for other tip-field angles
    c = fig.add_axes((.745, .2, .245, .58)); fs.grid(c)
    ac = R / 'tip_field_angle_check.csv'
    if ac.exists():
        g = pd.read_csv(ac); xd = np.logspace(-2.3, 1.2, 100)
        c.plot(xd, np.minimum(law * (1e-3 * xd * 12.) ** 2, 1.), color=C['ink'], lw=1.0, label='detuning law')
        for (phi_, h), col, mk in zip(g.groupby('tip_angle_deg'), (C['deemph'], C['blue'], C['orange'], C['violet']), ('o', 's', 'D', '^')):
            h = h[h.delta_Btip_mT != 0]
            c.plot(np.abs(h.comb_detuning_kHz), h.infidelity, ls='none', label=rf'$\varphi={phi_:g}^\circ$', **fs.marker_kw(col, mk, ms=4.2))
        c.legend(loc='lower left', bbox_to_anchor=(-.02, 1.0), ncol=3, columnspacing=.8, handletextpad=.3, borderaxespad=.2, handlelength=1.3)
        g.to_csv(D / 'sfig_tip_angle_check.csv', index=False)
    fs.logx(c, 2e-5, 30); fs.logy(c, 3e-6, 1.5)
    c.set_xlabel(r'Detuning of the comb $|\delta_{\rm c}|$ (kHz)'); c.set_ylabel('Gate infidelity $1-F$'); fs.panel(c, 'c', x=-.27, y=1.22)
    done(fig, 'sfig_tip', mag, ['tip_field_sensitivity.json', 'tip_field_scans.csv', 'tip_field_angle_check.csv'])


CALSERIES = [('nominal_N_B1.6_dual', r'12 $\mu$s, 14 tones', 'orange', 's', False), ('nominal_nuclear_B1.6_single', r'12 $\mu$s, 7 tones', 'orange', 'o', True),
             ('composable_N_B1.6_dual', r'12 $\mu$s, 14 tones, composable', 'aqua', 'D', False),
             ('robust_N_B1.6_dual_refined', r'robust 48 $\mu$s, 14 tones', 'blue', 's', False), ('robust_N_B1.6_single_seed1', r'robust 48 $\mu$s, 7 tones', 'blue', 'o', True)]


@figure('sfig_calibration_axes')
def sfig_calibration_axes():
    f_ = R / 'calibration_scans_L2.csv'
    if not f_.exists():
        return
    cal = pd.read_csv(f_); fig, axs = plt.subplots(1, 3, figsize=(fs.FULL, 2.75), layout='constrained', sharey=True)
    for a, (axis, xl, lim, band) in zip(axs, (('A_z', r'Error of the hyperfine coupling $\delta A_z$ (kHz)', 6.3, 2.), ('kappa', r'Error of the quadrupole coupling $\delta\kappa$ (kHz)', 6.3, 2.), ('B', r'Error of the external field $\delta B$ (mT)', 1.05, .1))):
        fs.grid(a); a.axvspan(-band, band, color=C['wash'], lw=0, zorder=0)
        for n, lab, col, mk, hollow in CALSERIES:
            g = cal[(cal.pulse == n) & (cal.axis == axis) & (cal.level == 'L2')].sort_values('offset')
            a.plot(g.offset, g.infidelity, lw=.9, label=lab, **fs.marker_kw(C[col], mk, ms=3.2, hollow=hollow))
        g4 = cal[(cal.axis == axis) & (cal.level == 'L4')]
        a.plot(g4.offset, g4.infidelity, ls='none', label='complete model (L4)', zorder=5, **fs.marker_kw(C['ink'], 'x', ms=4.5))
        fs.logy(a, 3e-6, 1.5); a.set_xlim(-lim, lim); a.set_xlabel(xl); fs.threshold(a, 1e-2, '', x=.02)
    axs[0].set_ylabel('Gate infidelity $1-F$')
    hh, ll = axs[0].get_legend_handles_labels()
    fig.legend(hh, ll, loc='outside upper center', ncol=3, columnspacing=1.4, handlelength=1.8)
    for a, t in zip(axs, 'abc'):
        fs.panel(a, t, x=-.02 if t != 'a' else -.2, y=1.02)
    done(fig, 'sfig_calibration_axes', cal, ['calibration_scans_L2.csv'])


@figure('sfig_transfer')
def sfig_transfer():
    f_ = R / 'transfer_function_study.csv'
    if not f_.exists():
        return
    df = pd.read_csv(f_); fig, (a, b) = plt.subplots(1, 2, figsize=(fs.FULL * .8, 2.6), layout='constrained', sharey=True)
    pulses = [('nominal_nuclear_B1.6_single', '7 tones', C['aqua'], 'D'), ('nominal_N_B1.6_dual', '14 tones', C['blue'], 'o'), ('composable_N_B1.6_dual', '14 tones, composable', C['orange'], 's')]
    for n, lab, col, mk in pulses:
        g = df[(df.pulse == n) & (df.kind == 'random_phase_deg')].groupby('level')
        a.plot(g.raw_infidelity.mean().index, g.raw_infidelity.mean().values, lw=.9, ls=(0, (3, 2)), **fs.marker_kw(col, mk, ms=3.8, hollow=True))
        a.plot(g.calibrated_frame_infidelity.mean().index, g.calibrated_frame_infidelity.mean().values, lw=1.0, label=lab, **fs.marker_kw(col, mk, ms=3.8))
        g = df[(df.pulse == n) & (df.kind == 'random_amplitude_percent')].groupby('level')
        b.plot(g.raw_infidelity.mean().index, g.raw_infidelity.mean().values, lw=1.0, label=lab, **fs.marker_kw(col, mk, ms=3.8))
    a.plot([], [], color=C['ink2'], lw=1.0, label='phase reference of the tones'); a.plot([], [], color=C['ink2'], lw=.9, ls=(0, (3, 2)), label='fixed phase reference')
    for ax, xl, t in ((a, 'Phase error per tone, r.m.s. (degrees)', 'a'), (b, 'Amplitude error per tone, r.m.s. (%)', 'b')):
        fs.grid(ax); ax.set_xscale('log'); fs.logy(ax, 3e-6, 1.5); ax.set_xlabel(xl); fs.threshold(ax, 1e-2, '1% error' if t == 'b' else '', x=.02, ha='left')
        ax.xaxis.set_major_formatter(fs.FuncFormatter(lambda v, _: f'{v:g}')); ax.xaxis.set_minor_formatter(fs.NullFormatter())
    a.set_xticks([1, 2, 5, 10, 20, 45]); b.set_xticks([.5, 1, 2, 3, 5])
    a.set_ylabel('Mean gate infidelity $1-F$'); a.legend(loc='lower left', bbox_to_anchor=(-.01, 1.0), ncol=2, columnspacing=1.0, borderaxespad=.2, handlelength=1.8)
    fs.panel(a, 'a', x=-.2, y=1.2); fs.panel(b, 'b', x=-.04, y=1.2)
    done(fig, 'sfig_transfer', df, ['transfer_function_study.csv'])


@figure('sfig_relaxation')
def sfig_relaxation():
    rl = j('relaxation_study'); rc = pd.read_csv(R / 'relaxation_channel.csv'); jf = rl['jump_flip_probability']; m = np.array(rl['m'])
    fig, (a, b) = plt.subplots(1, 2, figsize=(fs.FULL * .8, 2.5), layout='constrained')
    fs.grid(a)
    a.plot(m - .08, 1e6 * np.array(jf['lower']), ls='none', label='lower electron state', **fs.marker_kw(C['blue'], 'o', ms=4.8))
    a.plot(m + .08, 1e6 * np.array(jf['upper']), ls='none', label='upper electron state', **fs.marker_kw(C['orange'], 's', ms=4.8))
    a.plot(m - .08, 1e6 * np.array(jf['leading_order_lower']), ls='none', **fs.marker_kw(C['blue'], '_', ms=9)); a.plot(m + .08, 1e6 * np.array(jf['leading_order_upper']), ls='none', **fs.marker_kw(C['orange'], '_', ms=9))
    a.plot([], [], ls='none', label='leading order', **fs.marker_kw(C['ink2'], '_', ms=9))
    a.set_xticks(m, [f'{int(2 * x):+d}/2' for x in m]); a.set_xlabel('Nuclear level $m$ before the flip'); a.set_ylabel('Probability that the nucleus\nchanges state ($10^{-6}$ per flip)'); a.set_ylim(0, 5.8)
    a.legend(loc='lower left', bbox_to_anchor=(-.01, 1.0), ncol=3, columnspacing=1.0, handletextpad=.3, borderaxespad=.2); fs.panel(a, 'a', x=-.22, y=1.12)
    fs.grid(b); b.plot(rc.edge_lifetime_us * 1e-6, rc.added_infidelity, lw=1.0, **fs.marker_kw(C['blue'], 'o', ms=4.8))
    b.set_xscale('log'); fs.logy(b, 1e-6, 1); fs.threshold(b, 1e-2, '1% error', x=.985)
    for x, lab in ((5.3, 'pulsed readout\n5.3 s'), (.1, 'continuous\nprobing')):
        b.axvline(x, color=C['deemph'], lw=.6, zorder=1); b.text(x * .85, 2e-6, lab, ha='right', va='bottom', fontsize=FS - 1.0, color=C['mute'], linespacing=1.1)
    b.set_xlabel('Lifetime of the nuclear level $m=-7/2$ (s)'); b.set_ylabel('Added gate infidelity'); fs.panel(b, 'b', x=-.2, y=1.12)
    done(fig, 'sfig_relaxation', rc, ['relaxation_study.json', 'relaxation_channel.csv'])


# ==== MAIN ====
if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--only', default=''); args = ap.parse_args()
    names = [n for n in args.only.split(',') if n] or list(FIGURES)
    for n in names:
        FIGURES[n]()
    if not args.only:
        pd.DataFrame(MANIFEST).to_csv(ROOT / 'provenance/figure_manifest.csv', index=False)
