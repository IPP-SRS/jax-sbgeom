import jax
import jax.numpy as jnp
import numpy as onp
import pytest

import jax_sbgeom as jsb
from jax_sbgeom.coils import volume_mesh as VM

jax.config.update("jax_enable_x64", True)

N_S, N_U, N_V = 12, 3, 4
WIDTH, HEIGHT = 0.3, 0.2


def _coil(n = 40, wobble = 0.3, shift = 0.0, scale = 1.0):
    """A closed non-planar coil through n points, with the centroid frame. shift: moved by this length out of its
    plane (along y); scale: larger by this factor within its plane."""
    theta = 2 * onp.pi * onp.arange(n) / n
    points = onp.stack([3.0 + scale * onp.cos(theta), shift + wobble * onp.sin(2 * theta), 1.5 * scale * onp.sin(theta)], axis = -1)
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


# ------------------------------------------------------------------------------------------- between two coils
def _pair(around):
    """Two coils with their meshes: side by side (the second moved out of the plane of the first), or the second
    around the first. Returns the nodes [2, n_s, n_u, n_v, 3] and the centre lines [2, n_s, 3]."""
    coils = _coil(), (_coil(scale = 1.5) if around else _coil(shift = 0.5))
    s = jnp.arange(N_S) / N_S
    nodes = [onp.asarray(VM.structured_nodes(c, N_S, *_grid(WIDTH, HEIGHT))).reshape(N_S, N_U, N_V, 3) for c in coils]
    return onp.stack(nodes), onp.stack([onp.asarray(c.position(s)) for c in coils])


def _triangle_counts(tetrahedra):
    """In how many tetrahedra every triangle of a mesh is."""
    triangles = onp.sort(tetrahedra[:, [[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]]].reshape(-1, 3), axis = 1)
    return onp.unique(triangles, axis = 0, return_counts = True)[1]


def test_face_nodes():
    """The nodes of each of the four outer faces: one row per cross-section, ascending across the face."""
    addresses = VM.structured_node_addresses(N_S, N_U, N_V)
    fixed = {0 : (1, 0), 1 : (1, N_U - 1), 2 : (2, 0), 3 : (2, N_V - 1)}  # side -> (part of the address, its value)
    for side, (part, value) in fixed.items():
        face   = VM.face_nodes(N_S, N_U, N_V, side)
        across = 3 - part
        assert face.shape == (N_S, (N_U, N_V)[across - 1])
        assert onp.all(addresses[face][..., 0] == onp.arange(N_S)[:, None])
        assert onp.all(addresses[face][..., part] == value)
        assert onp.all(addresses[face][..., across] == onp.arange(face.shape[1])[None, :])


def test_tetrahedra_between_layers():
    """Layers of points that share one triangulation: every prism between two layers is three tetrahedra, which
    fill it and fit to those of the neighbouring prisms."""
    one = VM.tetrahedra_between_layers(onp.array([[0, 1, 2], [3, 4, 5]]), onp.array([[0, 1, 2]]))
    assert onp.array_equal(one, [[0, 1, 2, 5], [0, 1, 5, 4], [0, 4, 5, 3]])
    # three layers of a square of two triangles, with any node numbers: two skewed prisms on each other
    layers     = onp.array([[10, 11, 12, 13], [20, 21, 22, 23], [5, 6, 7, 8]])
    triangles  = onp.array([[0, 1, 2], [0, 2, 3]])
    tetrahedra = VM.tetrahedra_between_layers(layers, triangles)
    assert tetrahedra.shape == (2 * 2 * 3, 4)
    assert onp.array_equal(tetrahedra[:3], [[10, 11, 12, 22], [10, 11, 22, 21], [10, 21, 22, 20]])
    assert set(tetrahedra[:6].ravel().tolist()) == set(layers[:2].ravel().tolist())
    assert set(tetrahedra[6:].ravel().tolist()) == set(layers[1:].ravel().tolist())
    nodes  = onp.zeros((24, 3))
    square = onp.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    for height, numbers in enumerate(layers):
        nodes[numbers] = onp.concatenate([square + 0.3 * height, onp.full((4, 1), 2.0 * height)], axis = 1)
    volumes = _tetrahedron_volumes(nodes, tetrahedra)
    assert onp.all(volumes > 0) and abs(volumes.sum() - 4.0) < 1e-14
    count = _triangle_counts(tetrahedra)
    assert set(count.tolist()) == {1, 2} and onp.sum(count == 1) == 2 * 2 + 4 * 2 * 2  # two ends, four sides


@pytest.mark.parametrize("around", [False, True])
def test_facing_side(around):
    """The face of a coil that looks at another coil: the second side of the frame for coils side by side, the first
    for one coil around the other (the outside of the inner coil, the inside of the outer one)."""
    nodes, lines = _pair(around)
    sides = VM.facing_side(nodes[0], lines[1]), VM.facing_side(nodes[1], lines[0])
    assert sides == (1, 0) if around else set(sides) == {2, 3}
    for own, other, side in ((0, 1, sides[0]), (1, 0, sides[1])):
        def distance(side):
            face = nodes[own].reshape(-1, 3)[VM.face_nodes(N_S, N_U, N_V, side)].reshape(-1, 3)
            return onp.mean(onp.min(onp.linalg.norm(face[:, None] - lines[other][None], axis = -1), axis = 1))
        assert all(distance(side) < distance(another) for another in range(4) if another != side)


@pytest.mark.parametrize("around", [False, True])
def test_tetrahedra_between_coils(around):
    """The tetrahedra between the facing faces of two coils use the nodes of those faces and no others, each joins
    the two coils, none is flat, and with the tetrahedra of the two coils they are one mesh without cracks: the faces
    of the coils are cut along the same diagonals from both sides."""
    nodes, lines = _pair(around)
    n_one = N_S * N_U * N_V
    tetrahedra, sides, folded = VM.tetrahedra_between_coils(nodes[0], nodes[1], lines[0], lines[1], 0, n_one)
    assert sides == (VM.facing_side(nodes[0], lines[1]), VM.facing_side(nodes[1], lines[0])) and folded == 0
    faces  = [VM.face_nodes(N_S, N_U, N_V, side) + first for side, first in zip(sides, (0, n_one))]
    across = faces[0].shape[1]
    assert across == (N_V if around else N_U)
    assert tetrahedra.shape == (6 * N_S * (across - 1), 4)
    assert set(tetrahedra.ravel().tolist()) == set(onp.concatenate(faces, axis = None).tolist())
    of_second = tetrahedra >= n_one
    assert onp.all(of_second.any(axis = 1) & ~of_second.all(axis = 1))
    volumes = _tetrahedron_volumes(nodes.reshape(-1, 3), tetrahedra)
    assert onp.all(volumes > 0) or onp.all(volumes < 0)
    assert onp.min(onp.abs(volumes)) > 1e-3 * onp.mean(onp.abs(volumes))

    coil  = VM.tetrahedra_of_hexahedra(VM.structured_hexahedra(N_S, N_U, N_V))
    coils = [coil, coil + n_one]
    assert VM.interface_mismatch(coils[0], tetrahedra) == 0 and VM.interface_mismatch(coils[1], tetrahedra) == 0
    everything = onp.concatenate([*coils, tetrahedra])
    count      = _triangle_counts(everything)
    assert set(count.tolist()) == {1, 2}
    on_a_coil = 4 * N_S * ((N_U - 1) + (N_V - 1))  # triangles of the surface of one coil
    joined    = 2 * N_S * (across - 1)             # of them on the face that looks at the other coil
    assert onp.sum(count == 1) == 2 * (on_a_coil - joined) + 4 * N_S  # and the two open edges of the strip
    assert len(VM.surface_triangles(everything)) == onp.sum(count == 1)

    # the same tetrahedra with the nodes across the face of the first coil in the other order: the diagonals do not fit
    turned   = tetrahedra.copy()
    of_first = turned < n_one
    i, j, k  = VM.structured_node_addresses(N_S, N_U, N_V)[turned[of_first]].T
    turned[of_first] = (i * N_U + (j if around else N_U - 1 - j)) * N_V + (N_V - 1 - k if around else k)
    assert VM.interface_mismatch(coils[0], turned) > 0
    if not around:
        # the second coil with its first side reversed: every row across its face runs against that of the first coil
        *_, folded = VM.tetrahedra_between_coils(nodes[0], nodes[1][:, ::-1], lines[0], lines[1], 0, n_one)
        assert folded == N_S


# ------------------------------------------------------------- between coils whose cross-sections are turned
def _turned_coil(shift, twist, waves, n = 40, n_frame = 256):
    """_coil moved out of its plane by `shift`, with its cross-section turned about the centre line by the angle
    twist * sin(2 pi waves s) from the centroid frame: its faces do not look straight at a neighbour everywhere."""
    theta  = 2 * onp.pi * onp.arange(n) / n
    points = onp.stack([3.0 + onp.cos(theta), shift + 0.3 * onp.sin(2 * theta), 1.5 * onp.sin(theta)], axis = -1)
    line   = jsb.coils.convert_to_fourier_coil(jsb.coils.DiscreteCoil.from_positions(jnp.asarray(points)))
    s      = jnp.arange(n_frame) / n_frame
    radial  = onp.asarray(jsb.coils.FiniteSizeCoil.from_coil(line, jsb.coils.CentroidFrame).radial_vector(s))
    tangent = onp.asarray(line.tangent(s))
    second  = onp.cross(tangent / onp.linalg.norm(tangent, axis = 1, keepdims = True), radial)
    angle   = twist * onp.sin(2 * onp.pi * waves * onp.asarray(s))[:, None]
    return jsb.coils.FiniteSizeCoil.from_coil(line, jsb.coils.RadialVectorFrame, jnp.asarray(onp.cos(angle) * radial + onp.sin(angle) * second))


def _edges(coil, u, v, n = 256):
    """The four edges of a coil along it [n, 2, 2, 3]: the corners of its cross-sections."""
    ends = jnp.asarray([u[0], u[-1]]), jnp.asarray([v[0], v[-1]])
    return onp.asarray(VM.structured_nodes(coil, n, *ends)).reshape(n, 2, 2, 3)


def _room(coil_a, coil_b, u, v):
    return VM.room_between_coils(_edges(coil_a, u, v), _edges(coil_b, u, v))


def test_room_between_coils():
    """How far two coils stay apart: the distance of their planes less the height for two coils side by side, the
    distance of the two curves less the width for one around the other; negative by as much as they overlap; the
    same whichever coil is named first. The thickness of a layer on every side takes twice itself away."""
    u, v  = _grid(WIDTH, HEIGHT)
    flat  = _coil(wobble = 0.0)
    for shift in (0.5, 0.25, 0.15):
        beside = _coil(wobble = 0.0, shift = shift)
        assert abs(_room(flat, beside, u, v) - (shift - HEIGHT)) < 1e-3
        assert abs(_room(beside, flat, u, v) - (shift - HEIGHT)) < 1e-3
    around = _coil(wobble = 0.0, scale = 1.5)  # the two curves are 0.5 apart where they are nearest
    assert abs(_room(flat, around, u, v) - (0.5 - WIDTH)) < 2e-3
    layered = VM.layered_coordinates(WIDTH / 2, N_U, 0.03, 1, 0.03, 1), VM.layered_coordinates(HEIGHT / 2, N_V, 0.03, 1, 0.03, 1)
    assert abs(_room(flat, _coil(wobble = 0.0, shift = 0.5), *layered) - (0.5 - HEIGHT - 0.06)) < 1e-3


def test_inverted_tetrahedra():
    """The number of tetrahedra that are the other way round than most: none when all are alike, whichever way."""
    corners = onp.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    several = onp.stack([corners + shift for shift in range(5)])
    assert VM.inverted_tetrahedra(several) == 0 and VM.inverted_tetrahedra(several[:, [0, 2, 1, 3]]) == 0
    several[1] = several[1][[1, 0, 2, 3]]
    several[4] = several[4][[0, 1, 3, 2]]
    assert VM.inverted_tetrahedra(several) == 2 and VM.inverted_tetrahedra(several[:, [0, 2, 1, 3]]) == 2


@pytest.mark.parametrize("n_s", [24, 48])
@pytest.mark.parametrize("layers", [False, True])
@pytest.mark.parametrize("twist, waves", [(0.5, 1), (0.8, 1), (0.8, 2)])
def test_tetrahedra_between_turned_coils(twist, waves, layers, n_s):
    """Two coils that do not touch, the cross-section of the second turned against that of the first by up to
    `twist` radians along the coil. Up to 0.5 rad, and up to 0.8 rad without thin layers at the edges of the faces,
    the tetrahedra between them are all the same way round. With 0.8 rad and thin layers some are turned inside
    out: the mesh has no remedy for faces that do not look at each other, the frame of the coils must provide that,
    and inverted_tetrahedra is the check. In every case they are one mesh with the tetrahedra of the coils."""
    if layers:
        u = VM.layered_coordinates(0.15, 3, 0.02, 1, 0.02, 1)
        v = VM.layered_coordinates(0.10, 3, 0.02, 1, 0.02, 1)
    else:
        u, v = jnp.linspace(-0.15, 0.15, 4), jnp.linspace(-0.10, 0.10, 4)
    coils = _coil(), _turned_coil(0.6, twist, waves)
    assert _room(*coils, u, v) > 0.1
    s     = jnp.arange(n_s) / n_s
    shape = (n_s, len(u), len(v))
    nodes = [onp.asarray(VM.structured_nodes(c, n_s, u, v)).reshape(*shape, 3) for c in coils]
    lines = [onp.asarray(c.position(s)) for c in coils]
    n_one = n_s * len(u) * len(v)
    tetrahedra, _, folded = VM.tetrahedra_between_coils(nodes[0], nodes[1], lines[0], lines[1], 0, n_one)
    assert folded == 0
    inverted = VM.inverted_tetrahedra(onp.concatenate(nodes).reshape(-1, 3)[tetrahedra])
    if twist > 0.5 and layers:
        assert 0 < inverted < 0.05 * len(tetrahedra)
    else:
        assert inverted == 0, f"{inverted} of {len(tetrahedra)} tetrahedra are turned inside out"

    coil  = VM.tetrahedra_of_hexahedra(VM.structured_hexahedra(*shape))
    assert VM.interface_mismatch(coil, tetrahedra) == 0 and VM.interface_mismatch(coil + n_one, tetrahedra) == 0
    assert set(_triangle_counts(onp.concatenate([coil, coil + n_one, tetrahedra])).tolist()) == {1, 2}
