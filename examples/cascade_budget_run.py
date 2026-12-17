"""Where the energy goes in forced 2D MHD turbulence: the scale-by-scale budget, the transfer
split by term, the shell-to-shell transfer and the measured cascade time.

    python examples/cascade_budget_run.py [output root]

One forced run of 2D RMHD (eqtype="FLRMHD" with rho_i = 0, which IS RMHD and is where the
transfer diagnostics live), statistically steady, with diagnostics.flrmhd's transfer
functions time-averaged over the steady window. Everything is post-processing on states:
one extra right-hand side per sample for the flux, 22 transforms for the split by term and
16 per giver shell for the shell-to-shell map.

Physics, in code units (Alfven units, v_A = 1; box 2 pi x 2 pi, so k_min = 1; docs/numerics.md
"Diagnostics, flux and budget conventions"). u = zhat x grad phi, b = zhat x grad psi,

    d_t u = -(u.grad)u + (b.grad)b - grad p + f_u - nu (-lap)^h u
    d_t b = -(u.grad)b + (b.grad)u           + f_b - nu (-lap)^h b

Ornstein-Uhlenbeck forcing of both Elsasser fields z+- = phi +- psi on the shell FSHELL with
total injection rate eps (balanced, eps/2 each); hyper = 3 dissipation with equal
coefficients, nu = eps^(1/3) k_d^(-16/3), k_d = KD_FRACTION x the dealiased k_max. IF-lsrk33,
adaptive dt, started from rest.

What is saved (the time averages over t >= t_spinup, bins of width k_min):
    E_u(k), E_b(k)             kinetic and magnetic spectra,  sum (E_u + E_b) dk = E
    T(k), Pi(K)                nonlinear transfer and flux (Pi > 0 toward small scales)
    D(k)                       dissipation spectrum, sum D dk = the dissipation rate
    adv_u, lorentz, adv_b, stretch (k)     T(k) split by term (transfer_terms)
    uu, bu, bb, ub [K, Q]      shell-to-shell rates into shell K from shell Q (shell_transfer)
plus the per-sample Pi(K) (for its scatter), the time series, the realised injection rate,
and the final vorticity and current for a picture.

Profiles (TARANIS_CB_PROFILE):
    smoke   64^2,  t = 8            seconds; proves the machinery only
    mvp     256^2, t = 45           a few minutes on a laptop
    full    512^2, t = 45           the figure-quality run

Environment (all optional):
    TARANIS_CB_PROFILE  smoke|mvp|full     default smoke
    TARANIS_CB_ROOT     output root        default examples/data/cascade-budget (argv[1] wins)
    TARANIS_CB_EPS, TARANIS_CB_NU, TARANIS_CB_TEND, TARANIS_CB_TSPIN, TARANIS_CB_TSAMPLE
    TARANIS_PRECISION   field precision    default 64 HERE (set before taranis imports)

Output: <root>/<profile>/cascade.npz and meta.json. Not resumable (the run is minutes long);
rerunning overwrites. The companion notebook is examples/cascade-budget-2D.ipynb.

3D: the same diagnostics run unchanged on a dims=3, z_spectral=True state (gated in
tests/test_flrmhd_diagnostics.py); only this driver is 2D.
"""
import json
import os
import sys
import time

os.environ.setdefault("TARANIS_PRECISION", "64")

import numpy as np

import jax
import jax.numpy as jnp

import taranis as jr
from taranis import diagnostics as dg
from taranis.diagnostics import flrmhd as dgf
from taranis.run import _refresh_forcing_scale, block_of_steps
from taranis.timestepping import get_scheme

TWO_PI = 2.0*np.pi
HYPER = 3
SCHEME = "lsrk33"
CFL_SAFETY = 0.5
FSHELL = (1.5, 3.5)        # 2 <= k_perp <= 3 (edges off the integers)
FORCING_TAU = 0.5
FORCING_SEED = 1917
KD_FRACTION = 0.6
BIN_FACTOR = 1.0
NBLOCK = 20

DEFAULT_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data",
                            "cascade-budget")

_PROFILES = {
    #        n     t_end  t_spinup  t_sample
    "smoke": (64,  8.0,   4.0,      0.5),
    "mvp":   (256, 45.0,  15.0,     0.5),
    "full":  (512, 45.0,  15.0,     0.5),
}


def _env(name, default, cast=float):
    v = os.environ.get(name, "")
    return cast(v) if v != "" else default


def profile(name=None):
    """The resolved configuration (environment overrides applied): what meta.json records."""
    name = name or os.environ.get("TARANIS_CB_PROFILE", "smoke")
    if name not in _PROFILES:
        raise ValueError(f"TARANIS_CB_PROFILE must be one of {list(_PROFILES)}, got {name!r}")
    n, t_end, t_spin, t_sample = _PROFILES[name]
    eps = _env("TARANIS_CB_EPS", 1.0)
    kd = KD_FRACTION*n/3.0
    return dict(profile=name, n=n, eps=eps,
                nu=_env("TARANIS_CB_NU", eps**(1.0/3.0)*kd**(-16.0/3.0)), hyper=HYPER,
                t_end=_env("TARANIS_CB_TEND", t_end), t_spinup=_env("TARANIS_CB_TSPIN", t_spin),
                t_sample=_env("TARANIS_CB_TSAMPLE", t_sample), fshell=list(FSHELL),
                forcing_tau=FORCING_TAU, precision=os.environ["TARANIS_PRECISION"])


def make_params(cfg):
    return jr.Parameters(
        nx=cfg["n"], ny=cfg["n"], Lx=TWO_PI, Ly=TWO_PI, dims=2, eqtype="FLRMHD",
        eqpars=dict(rho_i=0.0, tau=1.0, diss=cfg["nu"], hyper=cfg["hyper"]),
        cfl_safety=CFL_SAFETY, adaptive_timestep=True, forcing=True, forcing_mode="elsasser",
        forcing_power_elsasser=(0.5*cfg["eps"], 0.5*cfg["eps"]), fshell=FSHELL,
        forcing_tau=cfg["forcing_tau"], forcing_seed=FORCING_SEED)


def sample(state, kgrid, params, edges):
    """Every diagnostic of one state, as a dict of float64 numpy arrays."""
    k, Eu, Eb = dg.perpspec(state, kgrid, params, bin_factor=BIN_FACTOR)[:3]
    _, Tp, Tm, _ = dgf.transfer(state, kgrid, params, bin_factor=BIN_FACTOR)
    K, Pi = dgf.fluxes(state, kgrid, params, bin_factor=BIN_FACTOR)[:2]
    _, terms = dgf.transfer_terms(state, kgrid, params, bin_factor=BIN_FACTOR)
    _, shells = dgf.shell_transfer(state, kgrid, params, edges=edges)
    _, _, _, D = dgf.kperp_kz_spectrum(state, kgrid, params, bin_factor=BIN_FACTOR)
    dk = BIN_FACTOR*TWO_PI/params.Lx
    out = dict(k=k, K=K, E_u=Eu, E_b=Eb, T=Tp + Tm, Pi=Pi, D=D[0]/dk, **terms, **shells)
    return {name: np.asarray(v, dtype=float) for name, v in out.items()}


def scalars(state, kgrid, params):
    en = dgf.energy(state, kgrid, params)
    dis = dgf.dissipation(state, kgrid, params)
    inj = dgf.injection(state, kgrid, params)
    return [float(v) for v in (state.t, en["E_ion"], en["E_mag"], dis["eps_perp"], inj["eps"])]


def main(root=None):
    cfg = profile()
    root = root or os.environ.get("TARANIS_CB_ROOT", DEFAULT_ROOT)
    out_dir = os.path.join(root, cfg["profile"])
    os.makedirs(out_dir, exist_ok=True)
    params = make_params(cfg)
    kgrid = jr.setup_kgrids(params)
    stepper, scheme = get_scheme(SCHEME)
    advance = jax.jit(lambda s: block_of_steps(s, kgrid, params, NBLOCK, scheme, stepper),
                      donate_argnums=(0,))
    state = jr.initialize(lambda x, y: jnp.zeros((2,) + x.shape), params)
    state = _refresh_forcing_scale(state, kgrid, params)
    edges = dgf.shell_edges(params)

    series, samples = [], []
    t_next = cfg["t_spinup"]
    steps, wall0 = 0, time.time()
    while float(state.t) < cfg["t_end"]:
        state = advance(state)
        steps += NBLOCK
        if not np.isfinite(float(state.t)):
            raise FloatingPointError(f"non-finite t after {steps} steps")
        series.append(scalars(state, kgrid, params))
        if float(state.t) >= t_next:
            samples.append(sample(state, kgrid, params, edges))
            t_next += cfg["t_sample"]
            t, Ek, Em, eps_d, _ = series[-1]
            print(f"t = {t:7.3f}  step {steps:7d}  E_u = {Ek:.4f}  E_b = {Em:.4f}  "
                  f"dissipation = {eps_d:.3f}  [{time.time() - wall0:.0f} s]", flush=True)
    if not samples:
        raise RuntimeError("no samples: t_end <= t_spinup")

    series = np.asarray(series)
    mean = {name: np.mean([s[name] for s in samples], axis=0) for name in samples[0]}
    om, jz = (np.asarray(jr.grids.ifft(-kgrid.ksq*state.fields[i], params))[0] for i in (0, 1))
    np.savez(os.path.join(out_dir, "cascade.npz"), edges=edges,
             Pi_samples=np.asarray([s["Pi"] for s in samples]),
             t=series[:, 0], E_u_t=series[:, 1], E_b_t=series[:, 2], eps_diss_t=series[:, 3],
             eps_inj_t=series[:, 4], vorticity=om, current=jz, nsamples=len(samples), **mean)
    cfg.update(steps=steps, wall_seconds=time.time() - wall0, nsamples=len(samples))
    with open(os.path.join(out_dir, "meta.json"), "w") as f:
        json.dump(cfg, f, indent=1)
    print(f"wrote {out_dir}/cascade.npz ({len(samples)} samples, {steps} steps, "
          f"{cfg['wall_seconds']:.0f} s)")
    return out_dir


def load(profile_name, root=None):
    """(dict of arrays, meta dict) of a finished run, or (None, None) if absent."""
    d = os.path.join(root or os.environ.get("TARANIS_CB_ROOT", DEFAULT_ROOT), profile_name)
    path = os.path.join(d, "cascade.npz")
    if not os.path.exists(path):
        return None, None
    with open(os.path.join(d, "meta.json")) as f:
        meta = json.load(f)
    return dict(np.load(path)), meta


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
