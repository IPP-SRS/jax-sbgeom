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


# ------------------------------------------------------------------------------------------------- between two coils
# Tetrahedra between the faces of two neighbouring coils that look at each other, on the nodes of those faces. Which
# faces and which triangles depends on where the coils are: this part of the topology is found once, with numpy, on the
# coils as they are, and kept while their shape changes.

def face_nodes(n_s : int, n_u : int, n_v : int, side : int):
    '''
    Node numbers of one of the four outer faces of a structured coil mesh.

    Parameters
    ----------
    side : int
        0: j = 0, 1: j = n_u - 1 (the two ends of the first direction of the frame), 2: k = 0, 3: k = n_v - 1
    Returns
    -------
    onp.ndarray [n_s, n_v] (sides 0, 1) or [n_s, n_u] (sides 2, 3)
        Row i: the nodes of the face on the cross-section i, ascending across the face
    '''
    numbers = onp.arange(n_s * n_u * n_v).reshape(n_s, n_u, n_v)
    return (numbers[:, 0], numbers[:, -1], numbers[:, :, 0], numbers[:, :, -1])[side]


def _face(nodes, side : int):
    return (nodes[:, 0], nodes[:, -1], nodes[:, :, 0], nodes[:, :, -1])[side]


def _curve_distance(line_a, line_b):
    '''Mean distance from the points of each polyline to the nearest point of the other, averaged over the two.'''
    distance = onp.linalg.norm(line_a[:, None, :] - line_b[None, :, :], axis = -1)
    return 0.5 * (distance.min(axis = 1).mean() + distance.min(axis = 0).mean())


def facing_side(nodes, line):
    '''
    The outer face of a structured coil mesh that looks at another coil: the one whose middle line is nearest to the
    centre line of that coil.

    Parameters
    ----------
    nodes : onp.ndarray [n_s, n_u, n_v, 3]
        Node positions of the mesh (structured_nodes, reshaped)
    line : onp.ndarray [n, 3]
        Points on the centre line of the other coil
    Returns
    -------
    int
        The side, as in face_nodes
    '''
    nodes, line = onp.asarray(nodes), onp.asarray(line)
    return int(onp.argmin([_curve_distance(_face(nodes, side).mean(axis = 1), line) for side in range(4)]))


def tetrahedra_between_layers(layers, triangles):
    '''
    Tetrahedra between layers of points that share one triangulation: the prism between a triangle and the same
    triangle of the next layer is split into three tetrahedra.

    The three sides of a prism are cut from the first corner of the triangle on one layer to the second corner on the
    next layer, from the second to the third and from the first to the third. Neighbouring prisms fit when their
    triangles list the corners of the shared edge in the same order.

    Parameters
    ----------
    layers : onp.ndarray [n_layers, n_points]
        Node numbers of the points of every layer
    triangles : onp.ndarray [n_triangles, 3]
        The triangles of a layer, as indices into its points
    Returns
    -------
    onp.ndarray [(n_layers - 1) * n_triangles * 3, 4]
        Node numbers of the tetrahedra, layer after layer; in a layer, triangle after triangle
    '''
    layers, triangles = onp.asarray(layers), onp.asarray(triangles)
    bottom, top = layers[:-1][:, triangles], layers[1:][:, triangles]   # [n_layers - 1, n_triangles, 3]
    b0, b1, b2  = onp.moveaxis(bottom, -1, 0)
    t0, t1, t2  = onp.moveaxis(top, -1, 0)
    split       = onp.stack([onp.stack(tetrahedron, axis = -1) for tetrahedron in ((b0, b1, b2, t2), (b0, b1, t2, t1), (b0, t1, t2, t0))], axis = -2)
    return split.reshape(-1, 4)


def _folded_rows(column_a, column_b, triangles):
    '''
    Number of cross-sections of the first face that the strip of triangles joins to a cross-section of the second
    face whose row of nodes runs the other way (more than 120 degrees apart): there the strip joins the inner side
    of one coil to the outer side of the other, and folds.
    '''
    n_a   = column_a.shape[0]
    edges = onp.sort(onp.concatenate([triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]]), axis = 1)
    rows_a, rows_b = edges[(edges[:, 0] < n_a) & (edges[:, 1] >= n_a)].T
    direction_a = column_a[rows_a, -1] - column_a[rows_a, 0]
    direction_b = column_b[rows_b - n_a, -1] - column_b[rows_b - n_a, 0]
    cosine      = onp.sum(direction_a * direction_b, axis = 1) / (onp.linalg.norm(direction_a, axis = 1) * onp.linalg.norm(direction_b, axis = 1))
    return int(onp.unique(rows_a[cosine < -0.5]).size)


def tetrahedra_between_coils(nodes_a, nodes_b, line_a, line_b, first_a : int, first_b : int):
    '''
    Tetrahedra between the faces of two structured coil meshes that look at each other. A strip of triangles joins
    the first edges of the two faces along the coils (frame_rotation.triangulate_between_polylines); it is repeated on
    every row of nodes across the faces, and the prisms between two rows are split into tetrahedra. No node is added.
    The faces of the coils are cut along the diagonals of tetrahedra_of_hexahedra, so that the tetrahedra fit to those
    of the coils (interface_mismatch), and the quadrilaterals between two prisms always from the first coil on one row
    to the second coil on the next, so that the prisms fit to each other.

    Parameters
    ----------
    nodes_a, nodes_b : onp.ndarray [n_s, n_u, n_v, 3]
        Node positions of the two meshes (structured_nodes, reshaped). The two faces must have the same number of
        nodes across.
    line_a, line_b : onp.ndarray [n, 3]
        Points on the centre lines of the two coils
    first_a, first_b : int
        Number of the first node of each coil in the common mesh
    Returns
    -------
    tetrahedra : onp.ndarray [6 * n_s * (n_across - 1), 4]
        Node numbers in the common mesh
    sides : (int, int)
        The face of each coil that is joined, as in face_nodes
    folded : int
        Number of cross-sections where the strip joins rows of nodes that run against each other (0 for coils whose
        frames point the same way where they meet)
    '''
    from .frame_rotation import triangulate_between_polylines

    nodes_a, nodes_b   = onp.asarray(nodes_a), onp.asarray(nodes_b)
    side_a, side_b     = facing_side(nodes_a, line_b), facing_side(nodes_b, line_a)
    column_a, column_b = _face(nodes_a, side_a), _face(nodes_b, side_b)
    _, triangles       = triangulate_between_polylines(column_a[:, 0], column_b[:, 0])
    numbers_a = face_nodes(*nodes_a.shape[:3], side_a) + first_a
    numbers_b = face_nodes(*nodes_b.shape[:3], side_b) + first_b
    layers    = onp.concatenate([numbers_a, numbers_b], axis = 0).T   # [n_across, 2 n_s]
    # The split of a prism cuts its sides along fixed diagonals. They are those of tetrahedra_of_hexahedra on a face
    # of the first direction; on a face of the second direction the layers have to run the other way.
    if side_a >= 2:
        layers = layers[::-1]
    # A triangle of the strip is (a, b, next b) or (a, b, next a). The second kind is taken as (a, next a, b): the
    # edge between the coils is then cut from a to b in both prisms that share it. That turns the triangle over, so
    # its tetrahedra are turned back.
    ends_on_a  = triangles[:, 2] < column_a.shape[0]
    ordered    = onp.where(ends_on_a[:, None], triangles[:, [0, 2, 1]], triangles)
    tetrahedra = tetrahedra_between_layers(layers, ordered)
    turned     = onp.tile(onp.repeat(ends_on_a, 3), len(layers) - 1)
    tetrahedra[turned] = tetrahedra[turned][:, [0, 1, 3, 2]]
    return tetrahedra, (side_a, side_b), _folded_rows(column_a, column_b, triangles)


def room_between_coils(edges_a, edges_b):
    '''
    How far two finite-size coils stay apart: the smallest distance by which a point on the surface of one coil is
    outside the cross-section of the other, taken in the cross-section whose centre is nearest to the point. Negative
    when the coils overlap, by the depth of the overlap.

    Parameters
    ----------
    edges_a, edges_b : onp.ndarray [n, 2, 2, 3]
        The four edges of each coil along it: the corners of its cross-sections (structured_nodes with the two ends of
        u and of v, reshaped). n has to resolve the coil: the cross-sections are taken as they are, not interpolated.
    Returns
    -------
    float
        The room between the coils [m]
    '''
    edges  = onp.asarray(edges_a), onp.asarray(edges_b)
    inside = -onp.inf
    for one, other in (edges, edges[::-1]):
        centre  = one.mean(axis = (1, 2))
        sides   = one[:, 1, 0] - one[:, 0, 0], one[:, 0, 1] - one[:, 0, 0]
        half    = [0.5 * onp.linalg.norm(side, axis = 1) for side in sides]
        axes    = [side / onp.linalg.norm(side, axis = 1, keepdims = True) for side in sides]
        # the surface of the other coil: its corners and the middles of its four sides
        points  = onp.concatenate([other, 0.5 * (other[:, :1] + other[:, 1:]).repeat(2, axis = 1), 0.5 * (other[:, :, :1] + other[:, :, 1:]).repeat(2, axis = 2)]).reshape(-1, 3)
        nearest = onp.argmin(onp.linalg.norm(points[:, None, :] - centre[None, :, :], axis = -1), axis = 1)
        offset  = points - centre[nearest]
        depth   = [h[nearest] - onp.abs(onp.sum(offset * axis[nearest], axis = 1)) for h, axis in zip(half, axes)]
        inside  = max(inside, float(onp.max(onp.minimum(*depth))))
    return -inside


def inverted_tetrahedra(corners):
    '''
    Number of tetrahedra that are the other way round than most of them (turned inside out), by the sign of their
    volume. 0 for a valid mesh whose tetrahedra all list their corners in the same sense.

    Parameters
    ----------
    corners : onp.ndarray [n_tetrahedra, 4, 3]
        Positions of the corners of every tetrahedron
    Returns
    -------
    int
    '''
    corners = onp.asarray(corners)
    signed  = onp.linalg.det(corners[:, 1:] - corners[:, :1])
    return int(min(onp.sum(signed > 0), onp.sum(signed < 0)))


def surface_triangles(tetrahedra):
    '''
    The triangles that belong to one tetrahedron only: the surface of a mesh of tetrahedra.

    Returns
    -------
    onp.ndarray [n, 3]
        Node numbers of every such triangle, ascending
    '''
    tetrahedra = onp.asarray(tetrahedra)
    triangles  = onp.sort(tetrahedra[:, [[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]]].reshape(-1, 3), axis = 1)
    triangles, count = onp.unique(triangles, axis = 0, return_counts = True)
    return triangles[count == 1]


def interface_mismatch(tetrahedra_a, tetrahedra_b):
    '''
    Number of triangles where two meshes of tetrahedra that share nodes do not fit: triangles of the surface of one,
    with all corners among the shared nodes, that are no triangles of the surface of the other. 0 for meshes that
    meet face to face; otherwise a quadrilateral is cut along one diagonal on one side and along the other on the
    other side, which leaves a crack although the nodes coincide.
    '''
    shared = onp.intersect1d(tetrahedra_a, tetrahedra_b)
    faces  = [surface_triangles(t) for t in (tetrahedra_a, tetrahedra_b)]
    faces  = [{tuple(f) for f in face[onp.isin(face, shared).all(axis = 1)].tolist()} for face in faces]
    return len(faces[0] ^ faces[1])
