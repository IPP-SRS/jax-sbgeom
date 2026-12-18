'''
Structured volume meshes of finite-size coils, in two parts:

- the topology (elements, and the address of every node and element) from integers alone. It is built once, with
  numpy, and does not change with the shape of the coil;
- the node positions as a jax function of the coil, its frame and the cross-section grid, so that they can be traced,
  compiled and differentiated.

A node has the address (i, j, k): i along the coil (the cross-section at s = i / n_s), j across the first direction of
the frame (p, radial) and k across the second (q). Its number is i * n_u * n_v + j * n_v + k. An element has the
address of its corner with the smallest i, j, k (the last layer along the coil closes on the first); its number is
i * (n_u - 1) * (n_v - 1) + j * (n_v - 1) + k.
'''
import jax.numpy as jnp
import numpy as onp

from .base_coil import FiniteSizeCoil


def structured_node_addresses(n_s : int, n_u : int, n_v : int):
    '''
    Address (i, j, k) of every node of a structured coil mesh, in the order of the nodes.

    Parameters
    ----------
    n_s : int
        Number of cross-sections along the coil
    n_u, n_v : int
        Number of nodes across the first and the second direction of the cross-section
    Returns
    -------
    onp.ndarray [n_s * n_u * n_v, 3]
        Addresses (i, j, k)
    '''
    return onp.stack(onp.meshgrid(onp.arange(n_s), onp.arange(n_u), onp.arange(n_v), indexing = 'ij'), axis = -1).reshape(-1, 3)


def structured_element_addresses(n_s : int, n_u : int, n_v : int):
    '''
    Address (i, j, k) of every element of a structured coil mesh, in the order of the elements: the corner with the
    smallest i, j and k.

    Returns
    -------
    onp.ndarray [n_s * (n_u - 1) * (n_v - 1), 3]
        Addresses (i, j, k)
    '''
    return structured_node_addresses(n_s, n_u - 1, n_v - 1)


def structured_hexahedra(n_s : int, n_u : int, n_v : int):
    '''
    Hexahedra of a structured coil mesh that is closed along the coil.

    The corners are in VTK order, with the local axes (xi, eta, zeta) along (j, k, i): for a right-handed frame
    (p, q, tangent) the elements have a positive Jacobian.

    Parameters
    ----------
    n_s : int
        Number of cross-sections along the coil
    n_u, n_v : int
        Number of nodes across the first and the second direction of the cross-section
    Returns
    -------
    onp.ndarray [n_s * (n_u - 1) * (n_v - 1), 8]
        Node numbers of the corners of every element
    '''
    i, j, k  = structured_element_addresses(n_s, n_u, n_v).T
    i_next   = (i + 1) % n_s
    node     = lambda i, j, k : i * n_u * n_v + j * n_v + k
    return onp.stack([node(i,      j, k), node(i,      j + 1, k), node(i,      j + 1, k + 1), node(i,      j, k + 1),
                      node(i_next, j, k), node(i_next, j + 1, k), node(i_next, j + 1, k + 1), node(i_next, j, k + 1)], axis = -1)


# Corners (VTK order of the hexahedron) of the six tetrahedra of a hexahedron. All six share the diagonal from corner 1
# to corner 7; each has a positive volume when the hexahedron has. It is the split of scikit-fem's MeshHex.to_meshtet.
_TETRAHEDRA_OF_HEXAHEDRON = onp.array([[0, 4, 1, 7], [0, 1, 3, 7], [1, 3, 7, 2], [7, 1, 2, 6], [1, 7, 5, 6], [4, 1, 7, 5]])


def tetrahedra_of_hexahedra(hexahedra):
    '''
    Split every hexahedron into six tetrahedra that share one diagonal of the hexahedron (from corner 1 to corner 7).

    Opposite faces of a hexahedron are cut along parallel diagonals, so the tetrahedra of neighbouring hexahedra of a
    structured mesh (structured_hexahedra) fit: every inner triangle belongs to two tetrahedra.

    Parameters
    ----------
    hexahedra : onp.ndarray [n, 8]
        Node numbers of the corners of every hexahedron, in VTK order
    Returns
    -------
    onp.ndarray [6 n, 4]
        Node numbers of the corners of every tetrahedron. The tetrahedra 6 e ... 6 e + 5 fill the hexahedron e.
    '''
    return onp.asarray(hexahedra)[:, _TETRAHEDRA_OF_HEXAHEDRON].reshape(-1, 4)


def layered_coordinates(half_width, n_core : int, thickness_low, layers_low : int, thickness_high, layers_high : int):
    '''
    Coordinates of the nodes across one direction of a cross-section that has a core (the winding pack) with layers
    (a casing) on both sides: the core from -half_width to half_width with n_core equally spaced nodes, below it
    layers_low equal layers of the total thickness thickness_low, above it layers_high of thickness_high.

    Parameters
    ----------
    half_width : float
        Half the width of the core
    n_core : int
        Number of nodes across the core, its two surfaces included
    thickness_low, thickness_high : float
        Total thickness of the layers on the negative and on the positive side
    layers_low, layers_high : int
        Number of layers on each side; 0 for none (its thickness is then not used)
    Returns
    -------
    jnp.ndarray [layers_low + n_core + layers_high]
        Coordinates, ascending. The core is the nodes layers_low ... layers_low + n_core - 1.
    '''
    core = jnp.linspace(-half_width, half_width, n_core)
    low  = -half_width - thickness_low * jnp.arange(layers_low, 0, -1) / max(layers_low, 1)
    high =  half_width + thickness_high * jnp.arange(1, layers_high + 1) / max(layers_high, 1)
    return jnp.concatenate([low, core, high])


def structured_nodes(coil : FiniteSizeCoil, n_s : int, u : jnp.ndarray, v : jnp.ndarray):
    '''
    Node positions of a structured mesh of a coil: on each of n_s cross-sections, equally spaced in the coil
    parameter, the grid position + u_j p + v_k q, with (p, q) the frame of the coil.

    Parameters
    ----------
    coil : FiniteSizeCoil (single)
        The coil and the frame (`coil.finite_size_frame`) that orients the cross-section.
    n_s : int
        Number of cross-sections along the coil, at s = i / n_s
    u : jnp.ndarray [n_u]
        Coordinates of the grid along the first direction of the frame (p), as lengths from the centre line
    v : jnp.ndarray [n_v]
        Coordinates of the grid along the second direction of the frame (q)
    Returns
    -------
    jnp.ndarray [n_s * n_u * n_v, 3]
        Node positions, in the order of structured_node_addresses
    '''
    s     = jnp.arange(n_s) / n_s
    x     = coil.position(s)
    p, q  = jnp.moveaxis(coil.finite_size_frame(s), -2, 0)
    nodes = x[:, None, None, :] + u[None, :, None, None] * p[:, None, None, :] + v[None, None, :, None] * q[:, None, None, :]
    return nodes.reshape(-1, 3)
