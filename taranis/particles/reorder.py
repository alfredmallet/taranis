#Code for re-ordering an instance of ParticleState.
#
#This code is adapted from Google Gemini AI output

from functools import partial
import jax
import jax.numpy as jnp

from .state import ParticleState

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
def compute_morton_codes_3d_32(x, bounds_min, bounds_max):
  """Computes 3D Morton (Z-order) keys for particle positions using 32-bit
  intigers.

  Args:
      x: Particle positions of shape (N, 3).
      bounds_min: Minimum domain bounds of shape (3,).
      bounds_max: Maximum domain bounds of shape (3,).

  Returns:
      1D array of uint32 Morton keys of shape (N,).
  """
  bits = 10 #max for uint32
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


def reorder_particle_state_3d(particle_state, ens, params):
    #particle_state is an instance of particle_state
    #ens is a list of ensembles indices to reorder -- you may not want to
    #reorder all ensembles at the same time
    #params is an instance of Parameters
    bonds_min = jnp.zeros((3,))
    bounds_max = jnp.zeros((3,)).at(0).set(params.Lx)
    bounds_max = bounds_max.at(1).set(params.Ly)
    bounds_max = bounds_max.at(2).set(params.Lz)
    sorted_x, sorted_v, sorted_w, sorted_rid = [], [], [], []
    for i in range(particle_state.x.shape[0]):
        if i in ens:
            codes = compute_morton_codes_3d_32(particle_state.x[i,:,:],
                                               bounds_min, bounds_max)
            # jnp.argsort compiles to a fast GPU radix sort (XLA Sort) for integer keys
            sort_idxs = jnp.argsort(codes)
            sorted_x.append(particle_state.x[i,sort_idx,:])
            sorted_v.append(particle_state.v[i,sort_idx,:])
            sorted_w.append(particle_state.w[i,sort_idx,:])
            sorted_rid.append(particle_stat.rid[i,sort_idx,:])
        else:
            sorted_x.append(particle_state.x[i,:,:])
            sorted_v.append(particle_state.v[i,:,:])
            sorted_w.append(particle_state.w[i,:,:])
            sorted_rid.append(particle_state.rid[i,:,:])
    #particle_state._replace(x=jnp.stack(sorted_x))
    #particle_state._replace(v=jnp.stack(sorted_v))
    #particle_state._replace(w=jnp.stack(sorted_w))
    return ParticleState(x=jnp.stack(sorted_x), v=jnp.stack(sorted_v),
                         w=jnp.stack(sorted_w), rid=jnp.stack(sorted_rid))

