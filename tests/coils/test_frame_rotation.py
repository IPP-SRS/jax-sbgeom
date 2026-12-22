import jax
import jax.numpy as jnp
import numpy as onp
import pytest

import jax_sbgeom as jsb
from jax_sbgeom.coils import frame_rotation as FR

jax.config.update("jax_enable_x64", True)

R_MAJOR, R_MINOR = 5.0, 1.0


def _ring_frame(phi, n=64):
    """Samples (x, t, p, q) of a planar circle of radius R_MINOR in the vertical plane at the toroidal angle phi,
    centred at the major radius R_MAJOR, with the centroid frame: p points away from the centre of the circle, and
    q = t x p is normal to the plane."""
    theta = 2 * onp.pi * onp.arange(n) / n
    e_r, e_z = onp.array([onp.cos(phi), onp.sin(phi), 0.0]), onp.array([0.0, 0.0, 1.0])
    p = onp.cos(theta)[:, None] * e_r + onp.sin(theta)[:, None] * e_z
    t = -onp.sin(theta)[:, None] * e_r + onp.cos(theta)[:, None] * e_z
    return R_MAJOR * e_r + R_MINOR * p, t, p, onp.cross(t, p)


def _field_period(n_coils, nfp, n=64):
    """The first n_coils of n_coils * nfp equally spaced rings: (x, t, p, q), each (n_coils, n, 3)."""
    return tuple(onp.stack(a) for a in zip(*[_ring_frame(2 * onp.pi * k / (n_coils * nfp), n) for k in range(n_coils)]))


def _allowed_between_rings(n_total):
    """Largest square side between neighbouring rings with the centroid frame. The tightest pair is at the inboard
    side: distance 2 (R - r) sin(a), and both cross-sections are turned by a against the line that joins them, with
    a half the angle between the planes."""
    a = onp.pi / n_total
    return 2 * (R_MAJOR - R_MINOR) * onp.sin(a) / (onp.cos(a) + onp.sin(a))


def _stacked_rings(angle, height=0.7, n=48):
    """Two coaxial horizontal rings one above the other, the cross-sections of both turned by `angle` from flat-on."""
    theta = 2 * onp.pi * onp.arange(n) / n
    radial = onp.stack([onp.cos(theta), onp.sin(theta), onp.zeros(n)], axis=1)
    tangent = onp.stack([-onp.sin(theta), onp.cos(theta), onp.zeros(n)], axis=1)
    p, q = FR.rotate_cross_section(jnp.asarray(radial), jnp.asarray(onp.cross(tangent, radial)), jnp.full(n, angle))
    x = 2.0 * radial
    return x, p, q, x + onp.array([0.0, 0.0, height]), p, q


@pytest.mark.parametrize("angle", [0.0, 0.3, onp.pi / 4, 1.1, onp.pi / 2])
def test_factor_of_stacked_rings(angle):
    # flat-on the factor is 1, corner-on sqrt(2), in between |cos| + |sin| of the angle; the distance is the height
    distance, factor = FR.distance_and_orientation_factor(*(jnp.asarray(a) for a in _stacked_rings(angle)))
    onp.testing.assert_allclose(distance, 0.7, rtol=1e-12)
    onp.testing.assert_allclose(factor, abs(onp.cos(angle)) + abs(onp.sin(angle)), rtol=1e-12)


def test_factor_ignores_the_component_along_the_coil():
    # the second ring sampled half a step further: the nearest point is no longer straight above
    x_a, p_a, q_a, x_b, p_b, q_b = _stacked_rings(0.0, n=48)
    half = onp.pi / 48
    turn = onp.array([[onp.cos(half), -onp.sin(half), 0.0], [onp.sin(half), onp.cos(half), 0.0], [0.0, 0.0, 1.0]])
    distance, factor = FR.distance_and_orientation_factor(
        *(jnp.asarray(a) for a in (x_a, p_a, q_a, x_b @ turn.T, onp.asarray(p_b) @ turn.T, onp.asarray(q_b) @ turn.T)))
    assert onp.all(onp.asarray(distance) > 0.7)
    onp.testing.assert_allclose(factor, 1.0, atol=1e-2)


@pytest.mark.parametrize("n_coils, nfp", [(1, 8), (2, 4), (4, 2), (8, 1)])
def test_minimum_allowed_distance_of_rings(n_coils, nfp):
    # the same torus of 8 rings, described by 1, 2, 4 or 8 coils per field period
    x, t, p, q = _field_period(n_coils, nfp)
    allowed = FR.minimum_allowed_distance(jnp.asarray(x), jnp.asarray(p), jnp.asarray(q), nfp)
    onp.testing.assert_allclose(allowed, _allowed_between_rings(8), rtol=1e-12)


def test_the_last_coil_pairs_with_the_turned_first_coil():
    x, t, p, q = _field_period(3, 4)
    distance, factor = FR.field_period_distance_and_factor(jnp.asarray(x), jnp.asarray(p), jnp.asarray(q), 4)
    following = _ring_frame(2 * onp.pi * 3 / 12)  # the first coil of the next field period, built directly
    d, f = FR.distance_and_orientation_factor(
        *(jnp.asarray(a) for a in (x[2], p[2], q[2], following[0], following[2], following[3])))
    onp.testing.assert_allclose(distance[2], d, rtol=1e-12)
    onp.testing.assert_allclose(factor[2], f, rtol=1e-12)


def test_rotate_cross_section_and_its_angle():
    x, t, p, q = _ring_frame(0.3)
    angle = 0.4 + 0.3 * onp.cos(2 * onp.pi * onp.arange(64) / 64)
    p_new, q_new = (onp.asarray(a) for a in FR.rotate_cross_section(jnp.asarray(p), jnp.asarray(q), jnp.asarray(angle)))
    onp.testing.assert_allclose(FR.angle_in_cross_section(p_new, p, q), angle, atol=1e-12)
    onp.testing.assert_allclose(onp.cross(t, p_new), q_new, atol=1e-12)  # still q = t x p
    onp.testing.assert_allclose(onp.sum(p_new * t, axis=-1), 0.0, atol=1e-12)


def test_net_winding_and_its_removal():
    x, t, p, q = _ring_frame(0.0, n=96)
    s = onp.arange(96) / 96
    periodic = 0.2 * onp.sin(2 * onp.pi * s) - 0.1 * onp.cos(6 * onp.pi * s)
    for turns in (-1, 0, 2):
        turned = onp.asarray(FR.rotate_cross_section(jnp.asarray(p), jnp.asarray(q), jnp.asarray(2 * onp.pi * turns * s + periodic))[0])
        assert FR.net_winding(turned, p, q) == turns
        closed = FR.smooth_rotation(turned, p, q)  # the ramp removed, nothing filtered
        assert FR.net_winding(closed, p, q) == 0
        onp.testing.assert_allclose(FR.angle_in_cross_section(closed, p, q), periodic, atol=1e-10)
        filtered = FR.smooth_rotation(turned, p, q, n_modes=1)  # only the first harmonic is kept
        onp.testing.assert_allclose(FR.angle_in_cross_section(filtered, p, q), 0.2 * onp.sin(2 * onp.pi * s), atol=1e-10)


def test_orient_outward():
    x, t, p, q = _ring_frame(1.0)
    same, cosine = FR.orient_outward(x, t, p)
    onp.testing.assert_allclose(same, p)
    assert abs(cosine - 1.0) < 1e-12
    flipped, cosine = FR.orient_outward(x, t, -p)
    onp.testing.assert_allclose(flipped, p)
    assert abs(cosine + 1.0) < 1e-12
    onp.testing.assert_allclose(FR.centroid_vectors(x, t), p, atol=1e-12)


def _turned_reference(x, t, p, q, amplitude):
    """Reference axes turned away from the centroid frame by a smooth angle that differs from coil to coil."""
    n_coils, n = x.shape[0], x.shape[1]
    s = onp.arange(n) / n
    angle = onp.stack([amplitude * (0.5 + onp.cos(2 * onp.pi * s + k)) for k in range(n_coils)])
    return tuple(onp.asarray(a) for a in FR.rotate_cross_section(jnp.asarray(p), jnp.asarray(q), jnp.asarray(angle)))


def test_optimize_rotation_recovers_the_room_between_rings():
    # Between equally spaced rings the best orientation is not the symmetric one (the centroid frame): when every
    # cross-section is turned by half the angle between the planes, it is flat-on to one neighbour and turned by the
    # whole angle against the other, and the mean of the two shares, (1 + cos 2a + sin 2a) / 2, is smaller than the
    # share cos a + sin a of the symmetric orientation. The optimisation finds this from turned reference axes.
    x, t, p, q = _field_period(2, 6)
    p_ref, q_ref = _turned_reference(x, t, p, q, 0.6)
    start = float(FR.minimum_allowed_distance(jnp.asarray(x), jnp.asarray(p_ref), jnp.asarray(q_ref), 6))
    coefficients = FR.optimize_rotation(x, p_ref, q_ref, 6, n_modes=3, sharpness=400.0)
    assert coefficients.shape == (2, 7)
    angle = jnp.asarray(coefficients) @ FR.fourier_angle_basis(64, 3).T
    reached = float(FR.minimum_allowed_distance(jnp.asarray(x), *FR.rotate_cross_section(jnp.asarray(p_ref), jnp.asarray(q_ref), angle), 6))
    a = onp.pi / 12
    best = 2 * (R_MAJOR - R_MINOR) * onp.sin(a) * 2 / (1 + onp.cos(2 * a) + onp.sin(2 * a))
    assert best > 1.03 * _allowed_between_rings(12)
    assert start < 0.95 * best
    assert (1 - 1e-3) * best < reached <= best * (1 + 1e-6)
    # the surrogate is smooth: the optimiser ends where its gradient is small, not at a kink of the factor
    gradient = jax.grad(FR.allowed_distance_objective)(
        jnp.asarray(coefficients), jnp.asarray(x), jnp.asarray(p_ref), jnp.asarray(q_ref), 6, 400.0)
    assert onp.max(onp.abs(onp.asarray(gradient))) < 1e-3


def test_optimize_rotation_within_a_limit():
    # With a limit no cross-section turns from the reference axes by more than it, and the room is not less than at
    # the start. Without one the same optimisation turns further (test above: by about 0.6 rad back).
    x, t, p, q = _field_period(2, 6)
    p_ref, q_ref = _turned_reference(x, t, p, q, 0.6)
    start = float(FR.minimum_allowed_distance(jnp.asarray(x), jnp.asarray(p_ref), jnp.asarray(q_ref), 6))
    coefficients = FR.optimize_rotation(x, p_ref, q_ref, 6, n_modes=3, sharpness=400.0, limit=0.2)
    angle = jnp.asarray(coefficients) @ FR.fourier_angle_basis(64, 3).T
    assert 0.05 < float(jnp.max(jnp.abs(angle))) <= 0.2
    reached = float(FR.minimum_allowed_distance(jnp.asarray(x), *FR.rotate_cross_section(jnp.asarray(p_ref), jnp.asarray(q_ref), angle), 6))
    assert reached > start
    free = jnp.asarray(FR.optimize_rotation(x, p_ref, q_ref, 6, n_modes=3, sharpness=400.0)) @ FR.fourier_angle_basis(64, 3).T
    assert float(jnp.max(jnp.abs(free))) > 0.3


def test_allowed_distance_objective_and_its_surrogate():
    x, t, p, q = _field_period(2, 4)
    zero = jnp.zeros((2, 5))
    true = FR.allowed_distance_objective(zero, jnp.asarray(x), jnp.asarray(p), jnp.asarray(q), 4)
    onp.testing.assert_allclose(-true, _allowed_between_rings(8), rtol=1e-12)
    smooth = FR.allowed_distance_objective(zero, jnp.asarray(x), jnp.asarray(p), jnp.asarray(q), 4, sharpness=1.0e4)
    assert true <= smooth < true + 1e-3  # the surrogate is above the true value and tends to it
    gradient = jax.grad(FR.allowed_distance_objective)(zero + 0.1, jnp.asarray(x), jnp.asarray(p), jnp.asarray(q), 4, 100.0)
    assert onp.all(onp.isfinite(onp.asarray(gradient)))


@pytest.mark.parametrize("amplitude", [0.0, 0.4, 0.9])
def test_minimax_rotation_does_not_depend_on_the_reference_axes(amplitude):
    # whatever the reference axes are turned by, the cross-sections end up at the centroid frame: the symmetric
    # orientation, which the pointwise rule gives between two equal neighbours, with +p outward. (12 rings: with 8
    # the two neighbours are seen a quarter turn of the square apart, and the orientation turned by half a quarter
    # turn is exactly as good.)
    x, t, p, q = _field_period(2, 6)
    p_ref, q_ref = _turned_reference(x, t, p, q, amplitude)
    angle = FR.minimax_rotation(x, p_ref, q_ref, 6, n_modes=4, cutoff_factor=3.0)
    assert angle.shape == (2, 64)
    p_new, q_new = (onp.asarray(a) for a in FR.rotate_cross_section(jnp.asarray(p_ref), jnp.asarray(q_ref), jnp.asarray(angle)))
    reached = float(FR.minimum_allowed_distance(jnp.asarray(x), jnp.asarray(p_new), jnp.asarray(q_new), 6))
    assert reached > 0.99 * _allowed_between_rings(12)
    assert onp.min(onp.sum(p_new * p, axis=-1)) > 0.995
    for c in range(2):
        assert FR.net_winding(p_new[c], p_ref[c], q_ref[c]) == 0


def test_minimax_rotation_needs_a_neighbour():
    x, t, p, q = _field_period(1, 1)
    with pytest.raises(ValueError, match="neighbour"):
        FR.minimax_rotation(x, p, q, 1)


def test_triangulate_between_polylines():
    # two coaxial regular polygons with different numbers of corners: every point is used, and the strip has the
    # area of the cylinder between the circles up to the error of the polygons
    def ring(n, z):
        theta = 2 * onp.pi * onp.arange(n) / n
        return onp.stack([onp.cos(theta), onp.sin(theta), onp.full(n, z)], axis=1)

    points, triangles = FR.triangulate_between_polylines(ring(40, 0.0), ring(64, 0.5))
    assert points.shape == (104, 3) and triangles.shape == (104, 3)
    assert set(triangles.ravel()) == set(range(104))
    a, b, c = (points[triangles[:, k]] for k in range(3))
    area = 0.5 * onp.linalg.norm(onp.cross(b - a, c - a), axis=1).sum()
    assert abs(area / (2 * onp.pi * 0.5) - 1.0) < 1e-2


@pytest.mark.parametrize("n_coils, nfp", [(1, 32), (4, 8), (32, 1)])
def test_intercoil_mesh_vectors_of_rings_point_outward(n_coils, nfp):
    # the strips between the rings make a torus: its normal at a ring is the outward direction of the ring, up to
    # the unevenness of the triangles (about two degrees for 32 rings; it grows when the rings are far apart)
    x, t, p, q = _field_period(n_coils, nfp)
    vectors = FR.intercoil_mesh_vectors(x, t, nfp)
    assert vectors.shape == x.shape
    onp.testing.assert_allclose(onp.linalg.norm(vectors, axis=-1), 1.0, atol=1e-12)
    onp.testing.assert_allclose(onp.sum(vectors * t, axis=-1), 0.0, atol=1e-12)
    assert onp.min(onp.sum(vectors * p, axis=-1)) > onp.cos(onp.radians(2.5))


def test_sample_frames_of_a_coil_set():
    x, t, p, q = _field_period(3, 4, n=40)
    coils = [jsb.coils.DiscreteCoil.from_positions(jnp.asarray(c)) for c in x]
    coilset = jsb.coils.FiniteSizeCoilSet.from_coils(coils, jsb.coils.CentroidFrame)
    xs, ts, ps, qs = FR.sample_frames(coilset, 40)
    assert xs.shape == ts.shape == ps.shape == qs.shape == (3, 40, 3)
    onp.testing.assert_allclose(xs, x, atol=1e-12)
    onp.testing.assert_allclose(ps, p, atol=1e-3)  # the centre of the polygon is the mean of its corners
    one = FR.sample_frame(jsb.coils.FiniteSizeCoil.from_coil(coils[1], jsb.coils.CentroidFrame), 40)
    for a, b in zip(one, (xs[1], ts[1], ps[1], qs[1])):
        onp.testing.assert_allclose(a, b, atol=1e-12)
    onp.testing.assert_allclose(onp.cross(onp.asarray(ts), onp.asarray(ps)), qs, atol=1e-10)  # q = t x p

    # a frame from radial vectors: the vectors that a method of this module gives go back into a coil
    coil = jsb.coils.FiniteSizeCoil.from_coil(coils[0], jsb.coils.RadialVectorFrame, jnp.asarray(ps[0]))
    onp.testing.assert_allclose(FR.sample_frame(coil, 40)[2], ps[0], atol=1e-10)
