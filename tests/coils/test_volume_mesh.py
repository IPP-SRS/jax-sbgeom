import jax
import jax.numpy as jnp
import numpy as onp
import pytest

import jax_sbgeom as jsb
from jax_sbgeom.coils import volume_mesh as VM

jax.config.update("jax_enable_x64", True)

N_S, N_U, N_V = 12, 3, 4
WIDTH, HEIGHT = 0.3, 0.2


def _coil(n = 40, wobble = 0.3):
    """A closed non-planar coil through n points, with the centroid frame."""
    theta = 2 * onp.pi * onp.arange(n) / n
    points = onp.stack([3.0 + onp.cos(theta), wobble * onp.sin(2 * theta), 1.5 * onp.sin(theta)], axis = -1)
    coil = jsb.coils.convert_to_fourier_coil(jsb.coils.DiscreteCoil.from_positions(jnp.asarray(points)))
    return jsb.coils.FiniteSizeCoil.from_coil(coil, jsb.coils.CentroidFrame)


def _grid(width, height):
    return jnp.linspace(-width / 2, width / 2, N_U), jnp.linspace(-height / 2, height / 2, N_V)


def _hexahedron_volumes(nodes, elements):
    """Volume of every hexahedron from the Jacobian at its centre (positive for a valid VTK corner order)."""
    x = nodes[elements]  # (E, 8, 3)
    corners = onp.array([[-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1], [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]])
    jacobian = onp.einsum("ai,eaj->eij", corners / 8.0, x)
    return 8.0 * onp.linalg.det(jacobian)


def test_addresses_number_the_nodes_and_elements():
    nodes = VM.structured_node_addresses(N_S, N_U, N_V)
    assert nodes.shape == (N_S * N_U * N_V, 3)
    i, j, k = nodes.T
    assert onp.array_equal(i * N_U * N_V + j * N_V + k, onp.arange(len(nodes)))
    elements = VM.structured_element_addresses(N_S, N_U, N_V)
    assert elements.shape == (N_S * (N_U - 1) * (N_V - 1), 3)
    hexahedra = VM.structured_hexahedra(N_S, N_U, N_V)
    # the first corner of an element is the node with the element's address
    assert onp.array_equal(nodes[hexahedra[:, 0]], elements)
    # the other corners are one step along j, j and k, k, and the same on the next cross-section
    steps = onp.array([[0, 0, 0], [0, 1, 0], [0, 1, 1], [0, 0, 1], [1, 0, 0], [1, 1, 0], [1, 1, 1], [1, 0, 1]])
    expected = (elements[:, None, :] + steps[None]) % onp.array([N_S, N_U + 1, N_V + 1])
    assert onp.array_equal(nodes[hexahedra], expected)


def test_every_node_is_used_and_the_mesh_closes_along_the_coil():
    hexahedra = VM.structured_hexahedra(N_S, N_U, N_V)
    assert onp.array_equal(onp.unique(hexahedra), onp.arange(N_S * N_U * N_V))
    last_layer = hexahedra[VM.structured_element_addresses(N_S, N_U, N_V)[:, 0] == N_S - 1]
    assert onp.all(last_layer[:, 4:] < N_U * N_V)  # the far face of the last layer is the first cross-section
    # an inner node belongs to eight elements, a node on a face to four, on an edge to two
    count = onp.bincount(hexahedra.ravel())
    _, j, k = VM.structured_node_addresses(N_S, N_U, N_V).T
    on_u, on_v = (j == 0) | (j == N_U - 1), (k == 0) | (k == N_V - 1)
    assert onp.array_equal(count, onp.where(on_u & on_v, 2, onp.where(on_u | on_v, 4, 8)))


def test_nodes_lie_on_the_cross_sections_of_the_coil():
    coil = _coil()
    u, v = _grid(WIDTH, HEIGHT)
    nodes = onp.asarray(VM.structured_nodes(coil, N_S, u, v))
    i, j, k = VM.structured_node_addresses(N_S, N_U, N_V).T
    s = jnp.arange(N_S) / N_S
    centre, tangent = onp.asarray(coil.position(s)), onp.asarray(coil.tangent(s))
    p, q = onp.moveaxis(onp.asarray(coil.finite_size_frame(s)), -2, 0)
    offset = nodes - centre[i]
    assert onp.max(onp.abs(onp.sum(offset * tangent[i], axis = -1))) < 1e-13
    assert onp.max(onp.abs(onp.sum(offset * p[i], axis = -1) - onp.asarray(u)[j])) < 1e-13
    assert onp.max(onp.abs(onp.sum(offset * q[i], axis = -1) - onp.asarray(v)[k])) < 1e-13


def test_elements_are_right_handed_and_fill_the_coil():
    coil = _coil()
    nodes = onp.asarray(VM.structured_nodes(coil, 96, *_grid(WIDTH, HEIGHT)))
    volumes = _hexahedron_volumes(nodes, VM.structured_hexahedra(96, N_U, N_V))
    assert onp.all(volumes > 0)
    # Pappus: the volume of the swept rectangle is its area times the length of the path of its centre
    assert abs(onp.sum(volumes) / (WIDTH * HEIGHT * float(coil.length())) - 1.0) < 2e-3


def test_same_nodes_as_the_volumetric_mesh():
    """mesh_coil_volumetric has the same nodes for an equally spaced grid, numbered from the other end of both
    directions of the cross-section, and the same elements."""
    coil = _coil()
    n = 4
    old_nodes, old_elements = jsb.coils.mesh_coil_volumetric(coil, N_S, n, WIDTH / 2, HEIGHT / 2)
    grid = lambda width : jnp.linspace(-width / 2, width / 2, n)
    nodes = onp.asarray(VM.structured_nodes(coil, N_S, grid(WIDTH), grid(HEIGHT))).reshape(N_S, n, n, 3)
    assert onp.max(onp.abs(nodes[:, ::-1, ::-1] - onp.asarray(old_nodes).reshape(N_S, n, n, 3))) < 1e-13
    # the old number of a node from its new one
    old_number = onp.arange(N_S * n * n).reshape(N_S, n, n)[:, ::-1, ::-1].ravel()
    as_sets = lambda elements : sorted(tuple(sorted(e)) for e in onp.asarray(elements).tolist())
    assert as_sets(old_number[VM.structured_hexahedra(N_S, n, n)]) == as_sets(old_elements)


def test_nodes_follow_the_grid_and_are_differentiable():
    coil = _coil()
    i, j, k = VM.structured_node_addresses(N_S, N_U, N_V).T
    nodes = lambda width : VM.structured_nodes(coil, N_S, *_grid(width, HEIGHT))
    derivative = onp.asarray(jax.jacfwd(nodes)(WIDTH))
    p = onp.asarray(coil.finite_size_frame(jnp.arange(N_S) / N_S))[:, 0]
    # a node moves along p by its share of half the width
    assert onp.max(onp.abs(derivative - (onp.linspace(-0.5, 0.5, N_U)[j])[:, None] * p[i])) < 1e-13
    compiled = jax.jit(nodes)
    assert onp.max(onp.abs(onp.asarray(compiled(WIDTH)) - onp.asarray(nodes(WIDTH)))) < 1e-13


def _tetrahedron_volumes(nodes, tetrahedra):
    x = nodes[tetrahedra]
    return onp.einsum("ei,ei->e", x[:, 1] - x[:, 0], onp.cross(x[:, 2] - x[:, 0], x[:, 3] - x[:, 0])) / 6.0


def test_tetrahedra_of_hexahedra():
    """Six tetrahedra per hexahedron: its corners, positive volumes, its volume in total, and a fit between
    neighbours (every inner triangle belongs to two tetrahedra, every triangle of the surface to one)."""
    hexahedra = VM.structured_hexahedra(N_S, N_U, N_V)
    tetrahedra = VM.tetrahedra_of_hexahedra(hexahedra)
    assert tetrahedra.shape == (6 * len(hexahedra), 4)
    of_one = tetrahedra.reshape(len(hexahedra), 24)
    assert all(set(t) == set(h) for t, h in zip(of_one.tolist(), hexahedra.tolist()))

    coil = _coil()
    nodes = onp.asarray(VM.structured_nodes(coil, N_S, *_grid(WIDTH, HEIGHT)))
    volumes = _tetrahedron_volumes(nodes, tetrahedra)
    assert onp.all(volumes > 0)
    # a brick is filled exactly; the hexahedra of a coil have curved faces, which the flat triangles cut
    cube = onp.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]], dtype = float)
    in_cube = _tetrahedron_volumes(cube, VM.tetrahedra_of_hexahedra(onp.arange(8)[None]))
    assert onp.all(in_cube > 0) and abs(in_cube.sum() - 1.0) < 1e-15
    assert abs(volumes.sum() / _hexahedron_volumes(nodes, hexahedra).sum() - 1.0) < 0.02

    triangles = onp.sort(tetrahedra[:, [[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]]].reshape(-1, 3), axis = 1)
    _, count = onp.unique(triangles, axis = 0, return_counts = True)
    assert set(count.tolist()) == {1, 2}
    quads_on_the_surface = 2 * N_S * ((N_U - 1) + (N_V - 1))
    assert onp.sum(count == 1) == 2 * quads_on_the_surface


def test_layered_coordinates():
    """A core with layers on both sides; without layers it is the core alone. A jax function of the sizes."""
    x = onp.asarray(VM.layered_coordinates(0.25, 4, 0.05, 1, 0.1, 2))
    assert onp.allclose(x, [-0.3, -0.25, -0.25 / 3, 0.25 / 3, 0.25, 0.3, 0.35], atol = 1e-15)
    assert onp.allclose(VM.layered_coordinates(0.2, 3, 0.0, 0, 0.0, 0), [-0.2, 0.0, 0.2], atol = 1e-15)
    assert onp.allclose(VM.layered_coordinates(0.2, 3, 0.06, 3, 0.0, 0), [-0.26, -0.24, -0.22, -0.2, 0.0, 0.2], atol = 1e-15)
    derivative = jax.jacfwd(lambda t : VM.layered_coordinates(0.25, 4, t, 2, 0.1, 2))(0.05)
    assert onp.allclose(derivative, [-1.0, -0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], atol = 1e-15)


def test_uneven_grid():
    """The grid of the cross-section is free: layers of another thickness on every side."""
    coil = _coil()
    u = jnp.asarray([-0.25, -0.15, 0.15, 0.2, 0.3])
    v = jnp.asarray([-0.2, -0.1, 0.1, 0.12])
    nodes = onp.asarray(VM.structured_nodes(coil, 96, u, v))
    volumes = _hexahedron_volumes(nodes, VM.structured_hexahedra(96, len(u), len(v)))
    assert onp.all(volumes > 0)
    # Pappus for every cell of the cross-section: its area times the length of the path of its centre
    _, j, k = VM.structured_element_addresses(96, len(u), len(v)).T
    swept = onp.bincount(j * (len(v) - 1) + k, weights = volumes)
    u, v = onp.asarray(u), onp.asarray(v)
    centres = nodes.reshape(96, len(u), len(v), 3)
    centres = 0.25 * (centres[:, :-1, :-1] + centres[:, 1:, :-1] + centres[:, :-1, 1:] + centres[:, 1:, 1:])
    path = onp.sum(onp.linalg.norm(onp.roll(centres, -1, axis = 0) - centres, axis = -1), axis = 0).ravel()
    area = onp.outer(onp.diff(u), onp.diff(v)).ravel()
    assert onp.max(onp.abs(swept / (area * path) - 1.0)) < 2e-3
