"""Independent output cadence, field compatibility, and distributed particle endpoints."""
import json
from contextlib import ExitStack

from _rmhd_testing import bootstrap, fresh_params
bootstrap()

import jax
import numpy as np
import pytest
import jax.numpy as jnp
import taranis as jr
from taranis.particles.state import init_particles
from taranis.snapshot_io import load_snapshot, load_particles, load_snapshot_dt, _restore_step


@pytest.mark.parametrize("backend", ["serial", "jax"])
def test_streams(tmp_path, backend):
    # Cross several slabs over two substeps. Empty slabs and unequal occupancy are legal.
    params = fresh_params(nx=np.int64(8), ny=8, nz=16, dims=3, Lz=np.float32(1), dt=.125,
                          adaptive_timestep=False, comm_backend=backend, forcing=False,
                          particles=dict(n=7, substeps=2, ensembles=[
                              dict(qm=1., init=dict(kind="ring", vperp=1., vz=9.))]))
    state = jr.initialize(lambda x, y, z: jnp.stack(jnp.broadcast_arrays(
        jnp.sin(x) + 0*z, jnp.cos(y) + 0*z)), params)
    ps = init_particles(params)
    with ExitStack() as managers:
        restart, fields, particles = [
            managers.enter_context(jr.analysis_manager_setup(params, tmp_path / name))
            for name in ("restart", "fields", "particles")]
        state, ps = jr.simulate_scan(
            state, jr.setup_kgrids(params), params, 4, 1., .375, restart, pstate=ps,
            field_mngr=fields, t_field=.25, particle_mngr=particles, t_particle=.125)
        assert list(restart.all_steps()) == [0, 1]
        assert list(fields.all_steps()) == [0, 1, 2]
        assert list(particles.all_steps()) == [0, 1, 2, 3]
    assert load_snapshot_dt(1, tmp_path / "restart") == .125
    for name, times in (("fields", [0., .25, .375]), ("particles", [0., .125, .25, .375])):
        for i, time in enumerate(times):
            path = tmp_path / name / str(i) / "metadata" / "metadata"
            meta = json.loads(path.read_text())
            assert (meta["nx"], meta["Lz"]) == (8, 1.)
            assert (meta["t"], meta["dt"], meta["dt_valid"]) == (time, .125 if i else 0., bool(i))
            if name == "particles":
                assert meta["field_t"] == (time - .125 if i else 0.)
    restored = load_snapshot(2, tmp_path / "fields", params)
    np.testing.assert_array_equal(state.fields, restored.fields)
    np.testing.assert_array_equal(jax.random.bits(restored.forcing_key, (8,)),
                                  jax.random.bits(state.forcing_key, (8,)))
    actual = load_particles(1, tmp_path / "restart", params)
    for p in (ps, actual):
        ids = np.asarray(p.id)[0]
        np.testing.assert_array_equal(np.sort(ids[ids >= 0]), np.arange(7))
    payload = _restore_step(tmp_path / "particles", 3, None)
    assert set(payload) == {"x", "v", "w", "id", "E", "B"}
    assert payload["id"].shape == payload["x"].shape[:2]
    assert payload["id"].dtype == np.int64
    np.testing.assert_array_equal(payload["id"], ps.id)
    if backend == "jax":
        assert ps.x.sharding.mesh.size == jax.device_count()


def test_restart_waits_for_cfl_boundary(tmp_path):
    params = fresh_params(nx=8, ny=8, nz=8, dims=3, adaptive_timestep=True,
                          cfl_every=3, comm_backend="serial", forcing=False)
    state = jr.initialize(lambda x, y, z: jnp.stack(jnp.broadcast_arrays(
        jnp.sin(x) + 0*z, jnp.cos(y) + 0*z)), params)
    with ExitStack() as managers:
        restart, fields = [
            managers.enter_context(jr.analysis_manager_setup(params, tmp_path / name))
            for name in ("restart", "fields")]
        end = jr.simulate(state, jr.setup_kgrids(params), params, 1e-9, 1e-9, restart,
                          field_mngr=fields, t_field=1e-9)
        assert list(restart.all_steps()) == [0, 1]
        assert list(fields.all_steps()) == [0, 1, 2, 3]
    assert float(end.t) == pytest.approx(3 * load_snapshot_dt(1, tmp_path / "restart"))
    assert float(load_snapshot(1, tmp_path / "restart", params).t) == float(end.t)


def test_particle_restart_ignores_inactive_ranks_and_checks_ensembles(tmp_path):
    ensemble = dict(qm=1., init=dict(kind="ring", vperp=1., vz=1.))
    def config(count):
        return fresh_params(nx=8, ny=8, nz=8, dims=3, comm_backend="serial",
                            particles=dict(n=5, ensembles=[ensemble] * count))

    params = config(2)
    state = jr.initialize(lambda x, y, z: jnp.stack(jnp.broadcast_arrays(
        jnp.sin(x) + 0*z, jnp.cos(y) + 0*z)), params)
    ps = init_particles(params)
    with jr.analysis_manager_setup(params, tmp_path / "0") as manager:
        jr.snapshot_io.save_snapshot(2, state, manager, params, ps)
        manager.wait_until_finished()
    (tmp_path / "1" / "1" / "default").mkdir(parents=True)
    actual = load_particles(2, tmp_path, params)
    np.testing.assert_array_equal(actual.id, ps.id)
    with pytest.raises(ValueError, match="saved particle x shape"):
        load_particles(2, tmp_path, config(1))


def test_new_rank_uses_control_rank_stream_index():
    from types import SimpleNamespace
    from taranis.analysis_io import OutputStream
    comm = SimpleNamespace(bcast=lambda value, root: 17)
    params = SimpleNamespace(rank=2, size=4, comm=comm)
    stream = OutputStream(SimpleNamespace(all_steps=lambda: []), 1., 0., params)
    assert stream.index == 17


def test_slab_checkpoint_and_batched_push(tmp_path):
    from taranis.particles import slabs

    def config(backend):
        return fresh_params(nx=8, ny=8, nz=16, dims=3, Lz=1., dt=.03125,
                            adaptive_timestep=False, comm_backend=backend, forcing=False,
                            particles=dict(n=41, substeps=2, ensembles=[
                                dict(qm=1., init=dict(kind="ring", vperp=1., vz=9.))]))

    params = config("jax")
    def run(nblock):
        state = jr.initialize(lambda x, y, z: jnp.stack(jnp.broadcast_arrays(
            jnp.sin(x) + 0*z, jnp.cos(y) + 0*z)), params)
        root = tmp_path / str(nblock)
        with ExitStack() as managers:
            restart, particles = [
                managers.enter_context(jr.analysis_manager_setup(params, root / name))
                for name in ("restart", "particles")]
            result = jr.simulate_scan(state, jr.setup_kgrids(params), params, nblock,
                                      1., 5 * params.dt, restart, pstate=init_particles(params),
                                      particle_mngr=particles, t_particle=3 * params.dt)
            assert list(particles.all_steps()) == [0, 1, 2]
        metadata = json.loads((root / "particles/1/metadata/metadata").read_text())
        assert metadata["field_t"] == 2 * params.dt
        times = np.loadtxt(root / "restart/particle_moments.txt")[:, 0]
        np.testing.assert_array_equal(times, np.arange(1, 6) * params.dt)
        return result

    reference, original = run(1)
    end, ps = run(4)
    np.testing.assert_allclose(end.fields, reference.fields)
    for actual, expected in zip(ps, original):
        np.testing.assert_allclose(actual, expected)
    root = tmp_path / "4/restart"
    restored = load_particles(1, root, params)
    assert restored.x.sharding == ps.x.sharding
    for slab, ids in enumerate(np.split(np.asarray(restored.id[0]), slabs.count(params))):
        live = ids[ids >= 0]
        np.testing.assert_array_equal(live, np.sort(live))
        positions = np.split(np.asarray(restored.x[0, :, 2]), slabs.count(params))[slab]
        assert np.all(np.asarray(slabs.owners(positions[ids >= 0], params)) == slab)

    serial = config("serial")
    dense = load_particles(1, root, serial)
    ids = np.asarray(ps.id[0])
    order = np.argsort(ids)[-41:]
    for saved, live in zip(dense[:-1], ps[:-1]):
        np.testing.assert_array_equal(saved[0, dense.id[0].argsort()], live[0, order])
    with jr.analysis_manager_setup(serial, tmp_path / "dense") as manager:
        jr.snapshot_io.save_snapshot(0, load_snapshot(1, root, serial), manager, serial, dense)
        manager.wait_until_finished()
    reloaded = load_particles(0, tmp_path / "dense", params)
    np.testing.assert_array_equal(np.sort(reloaded.id[0]), np.sort(ids))


@pytest.mark.parametrize("n", [2, 401])
def test_rank_local_initialization(monkeypatch, n):
    from types import SimpleNamespace
    from taranis.particles import slabs, state

    draws = []
    draw = state._draw_particles

    def record(params, init, key, live, slab, nslabs):
        draws.append((params.rank, slab, live))
        return draw(params, init, key, live, slab, nslabs)

    monkeypatch.setattr(state, "_draw_particles", record)
    ids = [[], []]
    for rank in range(4):
        params = SimpleNamespace(
            rank=rank, size=4, comm_backend="mpi4jax", spatial_dimensions=3,
            Lx=1., Ly=1., Lz=2., nz=16, dz=.125, n_ens=2,
            particles=dict(n=n, seed=42, ensembles=[
                dict(init=dict(kind="maxwellian", vth=1.)),
                dict(init=dict(kind="ring", vperp=1., vz=2.))]))
        ps = init_particles(params)
        assert ps.id.shape == (2, slabs.slab_capacity(params))
        for e in range(2):
            valid = np.asarray(ps.id[e]) >= 0
            ids[e].extend(np.asarray(ps.id[e])[valid])
            assert np.all(np.asarray(slabs.owners(ps.x[e, valid, 2], params)) == rank)
            assert np.all(np.asarray(ps.id[e])[~valid] == -1)
    assert all(rank == slab for rank, slab, _ in draws)
    assert sum(live for _, _, live in draws) == 2 * n
    for ensemble in ids:
        np.testing.assert_array_equal(ensemble, np.arange(n))
