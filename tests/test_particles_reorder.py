# Particle reordering in the live push and in saved snapshots.
from _rmhd_testing import bootstrap, checks, fresh_params, managed_manager, snap_dir

bootstrap()

import jax
import jax.numpy as jnp
import numpy as np

import taranis as jr
from taranis.particles.reorder import Morton_Z_order_particle_state_3d
from taranis.particles.state import init_particles, push_ensembles
from taranis.run import block_of_steps
from taranis.snapshot_io import load_particles, save_snapshot
from taranis.timestepping import get_scheme

DT = 1.0 / 32
NSTEPS = 8


def _params(ensembles, n, *, dims=2, **overrides):
    return fresh_params(dims=dims, comm_backend="serial", dt=DT,
                        particles=dict(seed=7, n=n, ensembles=ensembles), **overrides)


def _ensemble(qm, **overrides):
    return dict(qm=qm, init=dict(kind="maxwellian", vth=1.0), **overrides)


def _zero_fields(x, y, z=0.0):
    zero = jnp.zeros_like(x + y + z)
    return jnp.stack([zero, zero])


def _advance_one_step(params):
    kgrid = jr.setup_kgrids(params)
    stepper, scheme = get_scheme("lsrk33")
    return jax.jit(lambda carry: block_of_steps(carry, kgrid, params, 1, scheme, stepper)[0])


def test_particles_reorder_at_each_ensemble_cadence():
    """A ballistic particle changes Morton order as it overtakes stationary particles."""
    params = _params([_ensemble(0.0, dt_reorder=2 * DT),
                      _ensemble(0.0, dt_reorder=3 * DT),
                      _ensemble(0.0)], n=5, Lx=16.0)
    advance = _advance_one_step(params)
    state = jr.initialize(_zero_fields, params)
    ps = init_particles(params)
    # All y and z coordinates coincide, so Morton order is increasing x. Particle 1
    # moves one unit per step. The permutations below use its pre-push position.
    x = jnp.zeros_like(ps.x).at[:, :, 0].set(jnp.array([2.0, 1.5, 3.25, 5.25, 7.25]))
    v = jnp.zeros_like(ps.v).at[:, 1, 0].set(1.0 / DT)
    ps = ps._replace(x=x, v=v)

    start = [1, 0, 2, 3, 4]
    after_two = [0, 2, 1, 3, 4]
    after_four = [0, 2, 3, 1, 4]
    after_six = [0, 2, 3, 4, 1]
    # A fresh ensemble sorts at t=0. The default interval then stays in its first bin.
    expected = ([start, start, after_two, after_two, after_four, after_four, after_six],
                [start, start, start, after_two, after_two, after_two, after_six],
                [start] * 7)
    observed = []
    for _ in range(7):
        state, ps = advance((state, ps))
        observed.append(np.asarray(ps.rid[..., 1]))
    observed = np.stack(observed, axis=1)

    with checks() as c:
        for e, label in enumerate(("2 dt", "3 dt", "default interval")):
            c.check(f"particle row order at each push with {label}",
                    np.array_equal(observed[e], expected[e]),
                    f"got {observed[e].tolist()}, expected {expected[e]}")


def test_particle_snapshot_orders_by_rank_then_index():
    """Persist rank/index order with positions, velocities and work attached to each ID."""
    params = _params([_ensemble(1.0), _ensemble(2.0)], n=5)
    state = jr.initialize(_zero_fields, params)
    # The snapshot fixture uses raw key data for Orbax versions without typed-key support.
    state = state._replace(forcing_key=jax.random.key_data(state.forcing_key))
    ps = init_particles(params)
    # Synthetic originating ranks share local indices, even in a single-process writer.
    rid = jnp.array([[[1, 0], [0, 2], [1, 1], [0, 0], [0, 1]],
                     [[0, 1], [1, 0], [0, 0], [1, 2], [1, 1]]], dtype=jnp.int64)
    w = jnp.arange(ps.w.size, dtype=ps.w.dtype).reshape(ps.w.shape)
    ps = ps._replace(rid=rid, w=w, last=jnp.array([2, 3], dtype=ps.last.dtype))
    order = np.array([[3, 4, 1, 0, 2], [2, 0, 1, 4, 3]])
    ensemble = np.arange(rid.shape[0])[:, None]
    with snap_dir() as path, managed_manager(params, path) as manager:
        save_snapshot(0, state, manager, params, ps)
        manager.wait_until_finished()
        saved = load_particles(0, path, params)

    with checks() as c:
        for name in ("rid", "x", "v", "w"):
            expected = np.asarray(getattr(ps, name))[ensemble, order]
            c.check(f"snapshot {name} rows follow rank/index order",
                    np.array_equal(getattr(saved, name), expected),
                    f"saved IDs = {np.asarray(saved.rid).tolist()}")
        c.check("snapshot preserves each ensemble's reorder counter",
                np.array_equal(saved.last, ps.last))


def _live_fields(x, y):
    phi = 0.2 * jnp.cos(x) * jnp.sin(y)
    psi = 0.1 * (jnp.sin(x) + jnp.cos(2 * y))
    return jnp.stack([phi, psi])


def _trajectory(dt_reorder):
    params = _params([_ensemble(2.0, dt_reorder=dt_reorder)], n=32)
    state = jr.initialize(_live_fields, params)
    ps = init_particles(params)
    if dt_reorder == np.inf:
        # Skip the usual first-push sort too, giving an index-ordered reference run.
        ps = ps._replace(last=jnp.zeros_like(ps.last))
    advance = _advance_one_step(params)
    trajectory = []
    for _ in range(NSTEPS):
        state, ps = advance((state, ps))
        # Match rows by ID independently of the production snapshot sorter.
        order = np.argsort(np.asarray(ps.rid[0, :, 1]))
        trajectory.append({name: np.asarray(getattr(ps, name))[0, order]
                           for name in ("rid", "x", "v", "w")})
    return trajectory, np.asarray(ps.rid)


def test_particle_trajectories_survive_reordering():
    """Every step's position, velocity and cumulative work follow the same particle."""
    reordered, live_ids = _trajectory(2 * DT)
    reference, ref_live_ids = _trajectory(np.inf)

    with checks() as c:
        c.check("the reordered run changed the live particle row order",
                not np.array_equal(live_ids, ref_live_ids))
        for step, (got, ref) in enumerate(zip(reordered, reference), start=1):
            c.check(f"step {step}: identical particle IDs", np.array_equal(got["rid"], ref["rid"]))
            for name in ("x", "v", "w"):
                actual, expected = got[name], ref[name]
                c.check(f"step {step}: per-particle {name} matches the unsorted run",
                        np.allclose(actual, expected, rtol=1e-12, atol=1e-12),
                        f"max absolute difference = {np.max(np.abs(actual - expected)):.3e}")


def test_morton_order_uses_periodic_grid_coordinates():
    """Whole-box translations preserve locality while the carry stays unfolded."""
    with checks() as c:
        for dims in (2, 3):
            Lx, Ly, Lz = 1.0, 2.0, 4.0
            lengths = np.array([Lx, Ly, Lz])
            box = dict(Lx=Lx, Ly=Ly)
            if dims == 3:
                box["Lz"] = Lz
            params = _params([_ensemble(0.0)], n=3, dims=dims, **box)
            state = jr.initialize(_zero_fields, params)
            ps = init_particles(params)
            advance = _advance_one_step(params)
            folded = lengths * np.array([[0.75, 0.75, 0.75],
                                         [0.25, 0.25, 0.25],
                                         [0.75, 0.25, 0.25]])
            if dims == 2:
                folded[:, 2] = 0.0
            unfolded = folded.copy()
            unfolded[0, :dims] -= 2 * lengths[:dims]
            unfolded[1, :dims] += 3 * lengths[:dims]
            at_seam = np.zeros_like(folded)
            at_seam[:, :dims] = np.array([-1 / 128, 1 + 1 / 128, 0.5])[:, None] * lengths[:dims]
            cases = [("in the box", folded), ("several boxes away", unfolded),
                     ("just across the periodic seam", at_seam)]
            if dims == 2:
                different_z = folded.copy()
                different_z[:, 2] = [0.0, 3.0, -3.0]
                cases.append(("with different z on the same xy plane", different_z))
            for label, positions in cases:
                initial = ps._replace(x=jnp.asarray(positions[None]), v=jnp.zeros_like(ps.v))
                _, pushed = advance((state, initial))
                ids = np.asarray(pushed.rid[0, :, 1])
                c.check(f"{dims}D {label}: same Morton order as folded grid coordinates",
                        np.array_equal(ids, [1, 2, 0]), f"got {ids.tolist()}")
                c.check(f"{dims}D {label}: positions stay unchanged by the permutation",
                        np.array_equal(pushed.x[0], positions[ids]))


def test_particle_restart_preserves_reorder_schedule():
    """A snapshot on either side of a sort preserves when the next sort happens."""
    params = _params([_ensemble(0.0, dt_reorder=2 * DT)], n=3)
    state = jr.initialize(_zero_fields, params)
    ps = init_particles(params)
    x = jnp.zeros_like(ps.x).at[0, :, 0].set(jnp.array([2.0, 1.5, 3.25]))
    v = jnp.zeros_like(ps.v).at[0, 1, 0].set(1.0 / DT)
    w = jnp.arange(ps.w.size, dtype=ps.w.dtype).reshape(ps.w.shape)
    advance = _advance_one_step(params)
    uninterrupted = [(state, ps._replace(x=x, v=v, w=w))]
    for _ in range(5):
        uninterrupted.append(advance(uninterrupted[-1]))

    with checks() as c, snap_dir() as path, managed_manager(params, path) as manager:
        # At t=2 dt the upcoming push sorts. At t=3 dt that sort has happened.
        for step, saved_bin, next_orders in (
            (2, 0, ([0, 2, 1], [0, 2, 1], [0, 2, 1])),
            (3, 1, ([0, 1, 2], [0, 2, 1])),
        ):
            fluid, particles = uninterrupted[step]
            checkpoint = fluid._replace(forcing_key=jax.random.key_data(fluid.forcing_key))
            save_snapshot(step, checkpoint, manager, params, particles)
            manager.wait_until_finished()
            restored = load_particles(step, path, params)
            c.check(f"step {step}: checkpoint keeps the last reorder bin",
                    np.array_equal(restored.last, [saved_bin]))
            # Resume the restored particle carry with the corresponding fluid state.
            for next_step, order in enumerate(next_orders, start=step + 1):
                fluid, restored = advance((fluid, restored))
                ref_fluid, reference = uninterrupted[next_step]
                ids = np.asarray(restored.rid[0, :, 1])
                restored_order = np.argsort(ids)
                ref_order = np.argsort(np.asarray(reference.rid[0, :, 1]))
                c.check(f"restart {step}, step {next_step}: expected sort schedule",
                        np.array_equal(ids, order)
                        and np.array_equal(restored.last, reference.last),
                        f"got IDs {ids.tolist()} and bin {np.asarray(restored.last)}")
                c.check(f"restart {step}, step {next_step}: same time and particle records by ID",
                        float(fluid.t) == float(ref_fluid.t)
                        and all(np.array_equal(getattr(restored, field)[0, restored_order],
                                               getattr(reference, field)[0, ref_order])
                                for field in ("rid", "x", "v", "w")))


def test_particle_reorder_at_irregular_step_times():
    """Probe decimal boundaries and a jump across more than one reorder interval."""
    interval = 0.1
    params = _params([_ensemble(0.0, dt_reorder=interval)], n=3)
    state = jr.initialize(_zero_fields, params)
    ps = init_particles(params)
    ps = ps._replace(v=jnp.zeros_like(ps.v))
    kgrid = jr.setup_kgrids(params)
    push = jax.jit(lambda particles, t, dt: push_ensembles(
        particles, state._replace(t=t), kgrid, params, dt)[0])

    # Give each push a known Morton order that differs from the expected incoming
    # order. This makes an extra sort observable even between two scheduled sorts.
    cases = (
        (0.0, 0, [2, 0, 1], [2, 0, 1]),
        (np.nextafter(interval, 0.0), 0, [1, 2, 0], [2, 0, 1]),
        (interval, 1, [1, 0, 2], [1, 0, 2]),
        (np.nextafter(interval, np.inf), 1, [0, 2, 1], [1, 0, 2]),
        (0.36, 3, [2, 1, 0], [2, 1, 0]),
        (0.37, 3, [1, 2, 0], [2, 1, 0]),
        (0.6, 6, [0, 1, 2], [0, 1, 2]),
        (0.61, 6, [1, 0, 2], [0, 1, 2]),
    )
    next_times = [case[0] for case in cases[1:]] + [0.62]
    with checks() as c:
        for (t, expected_bin, morton_order, expected_order), end in zip(cases, next_times):
            x_by_id = jnp.asarray(np.argsort(morton_order) + 1.0)
            x = jnp.zeros_like(ps.x).at[:, :, 0].set(x_by_id[ps.rid[..., 1]])
            ps = push(ps._replace(x=x), jnp.float64(t), jnp.float64(end - t))
            ids = np.asarray(ps.rid[0, :, 1])
            c.check(f"push at t={t:.17g}: bin and row order",
                    np.array_equal(ps.last, [expected_bin]) and np.array_equal(ids, expected_order),
                    f"got bin {np.asarray(ps.last).tolist()} and IDs {ids.tolist()}")


def test_morton_3d_octants_ties_and_single_particle():
    """Use a rectangular box with all octants and several rows in one Morton bin."""
    params = _params([_ensemble(0.0), _ensemble(0.0)], n=10)
    ps = init_particles(params)
    lengths = np.array([2.0, 4.0, 8.0])
    # The high quantized bit marks the octant; x, y and z contribute 1, 2 and 4.
    octants = np.array([[0.125 + 0.5 * ((code >> bit) & 1) for bit in range(3)]
                        for code in range(8)])
    by_octant = np.vstack([octants[0], octants[0], octants[0] - 1 / 4096, octants[1:]])
    shuffled = [8, 2, 5, 0, 6, 9, 7, 1, 3, 4]
    # The three tied rows should keep their input order, including the near-coincident row.
    expected = [1, 3, 7, 8, 9, 2, 4, 6, 0, 5]
    ps = ps._replace(x=ps.x.at[1].set(by_octant[shuffled] * lengths),
                     w=jnp.arange(ps.w.size, dtype=ps.w.dtype).reshape(ps.w.shape),
                     last=jnp.array([2, 5], dtype=ps.last.dtype))
    sort = jax.jit(lambda particles: Morton_Z_order_particle_state_3d(
        particles, 1, *lengths))
    sorted_ps = sort(ps)
    single = ps._replace(x=ps.x[:, :1], v=ps.v[:, :1], w=ps.w[:, :1], rid=ps.rid[:, :1])
    sorted_single = sort(single)

    with checks() as c:
        for field in ("rid", "x", "v", "w"):
            got, original = np.asarray(getattr(sorted_ps, field)), np.asarray(getattr(ps, field))
            c.check(f"{field}: full permutation with stable ties in the selected ensemble",
                    np.array_equal(got[1], original[1, expected]))
            c.check(f"{field}: the other ensemble is unchanged", np.array_equal(got[0], original[0]))
        c.check("the spatial sorter preserves reorder counters",
                np.array_equal(sorted_ps.last, ps.last))
        c.check("one particle per ensemble survives unchanged",
                all(np.array_equal(before, after) for before, after in zip(single, sorted_single)))


if __name__ == "__main__":
    test_particles_reorder_at_each_ensemble_cadence()
    test_particle_snapshot_orders_by_rank_then_index()
    test_particle_trajectories_survive_reordering()
    test_morton_order_uses_periodic_grid_coordinates()
    test_particle_restart_preserves_reorder_schedule()
    test_particle_reorder_at_irregular_step_times()
    test_morton_3d_octants_ties_and_single_particle()
