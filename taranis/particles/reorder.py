#Code for re-ordering an instance of ParticleState.
#
#This code is adapted from Google Gemini AI output

import jax
import jax.numpy as jnp


@jax.jit
def _expand_bits_10(x):
  #Expands a 10-bit integer into 30 bits by inserting two zeros after each bit
  x = x.astype(jnp.uint32) & 0x000003FF
  x = (x | (x << 16)) & 0x030000FF
  x = (x | (x << 8)) & 0x0300F00F
  x = (x | (x << 4)) & 0x030C30C3
  x = (x | (x << 2)) & 0x09249249
  return x


@jax.jit
def _expand_bits_16(x):
  #Expands a 16-bit integer into 32 bits by inserting one zero after each bit
  x = x.astype(jnp.uint32) & jnp.uint32(0x0000FFFF)
  x = (x | (x << jnp.uint32(8))) & jnp.uint32(0x00FF00FF)
  x = (x | (x << jnp.uint32(4))) & jnp.uint32(0x0F0F0F0F)
  x = (x | (x << jnp.uint32(2))) & jnp.uint32(0x33333333)
  x = (x | (x << jnp.uint32(1))) & jnp.uint32(0x55555555)
  return x


@jax.jit
def _compute_morton_codes_3d_32(x, bounds_min, bounds_max):
  """Computes 3D Morton (Z-order) keys for particle positions using 32-bit
  integers.

  Args:
      x: Particle positions of shape (N, 3).
      bounds_min: Minimum domain bounds of shape (3,).
      bounds_max: Maximum domain bounds of shape (3,).

  Returns:
      1D array of uint32 Morton keys of shape (N,).
  """
  bits = 10 #max for uint32 in 3d
  grid_max = (1 << bits) - 1
  # Normalize positions to [0, 1] and quantize to integer grid indices
  norm_x = (x - bounds_min) / (bounds_max - bounds_min)
  norm_x = jnp.clip(norm_x, 0.0, 1.0)
  ix = jnp.floor(norm_x[:, 0] * grid_max).astype(jnp.uint32)
  iy = jnp.floor(norm_x[:, 1] * grid_max).astype(jnp.uint32)
  iz = jnp.floor(norm_x[:, 2] * grid_max).astype(jnp.uint32)
  # Interleave bits: z in bit 2, y in bit 1, x in bit 0
  xx = _expand_bits_10(ix)
  yy = _expand_bits_10(iy)
  zz = _expand_bits_10(iz)
  return (zz << 2) | (yy << 1) | xx


@jax.jit
def _compute_morton_codes_2d_32(x, bounds_min, bounds_max):
  """Computes 2D Morton (Z-order) keys for particle positions using 32-bit
  integers.

  Args:
      x: Particle positions of shape (N, 2).
      bounds_min: Minimum domain bounds of shape (2,).
      bounds_max: Maximum domain bounds of shape (2,).

  Returns:
      1D array of uint32 Morton keys of shape (N,).
  """
  bits = 16 #max for uint32 in 2d
  grid_max = (1 << bits) - 1
  # Normalize positions to [0, 1] and quantize to integer grid indices
  norm_x = (x - bounds_min) / (bounds_max - bounds_min)
  norm_x = jnp.clip(norm_x, 0.0, 1.0)
  ix = jnp.floor(norm_x[:, 0] * grid_max).astype(jnp.uint32)
  iy = jnp.floor(norm_x[:, 1] * grid_max).astype(jnp.uint32)
  # Interleave bits: y in bit 1, x in bit 0
  xx = _expand_bits_16(ix)
  yy = _expand_bits_16(iy)
  return (yy << 1) | xx


def Morton_Z_order_particle_state_2d(particle_state, e, Lx, Ly):
    # The 2D field gather uses only x and y, even though particles also carry z.
    return _morton_order_particle_state(
        particle_state, e, jnp.stack([Lx, Ly]), _compute_morton_codes_2d_32
    )


def Morton_Z_order_particle_state_3d(particle_state, e, Lx, Ly, Lz):
    return _morton_order_particle_state(
        particle_state, e, jnp.stack([Lx, Ly, Lz]), _compute_morton_codes_3d_32
    )


def _morton_order_particle_state(particle_state, e, lengths, compute_codes):
    # Wrap only the coordinates used for the keys, matching the periodic field gather.
    # Permute the original unfolded positions so trajectories stay continuous.
    positions = particle_state.x[e, :, :lengths.size]
    wrapped = jnp.mod(positions, lengths)
    # Roundoff can return the upper boundary, which the gather treats as grid index 0.
    wrapped = jnp.where(wrapped == lengths, 0.0, wrapped)
    codes = compute_codes(wrapped, jnp.zeros_like(lengths), lengths)
    sort_idxs = jnp.argsort(codes)
    return particle_state._replace(
        x=particle_state.x.at[e].set(particle_state.x[e, sort_idxs, :]),
        v=particle_state.v.at[e].set(particle_state.v[e, sort_idxs, :]),
        w=particle_state.w.at[e].set(particle_state.w[e, sort_idxs, :]),
        rid=particle_state.rid.at[e].set(particle_state.rid[e, sort_idxs, :]),
    )


@jax.jit
def rid_order_particle_state(particle_state):
    """Order each ensemble by originating rank and then rank-local particle ID."""
    xs, vs, ws, rids = [], [], [], []
    for e in range(particle_state.x.shape[0]):
        ranks, ids = particle_state.rid[e].T
        sort_idxs = jnp.lexsort((ids, ranks))
        xs.append(particle_state.x[e,sort_idxs,:])
        vs.append(particle_state.v[e,sort_idxs,:])
        ws.append(particle_state.w[e,sort_idxs,:])
        rids.append(particle_state.rid[e,sort_idxs,:])
    return particle_state._replace(x=jnp.stack(xs), v=jnp.stack(vs),
                                   w=jnp.stack(ws), rid=jnp.stack(rids))
