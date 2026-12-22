'''
Orientation of the rectangular cross-section along the coils of a coil set: how the cross-sections of neighbouring
coils face each other, and rotations of the cross-section about the tangent that leave more room between them.

Everything works on samples of the coils of one field period, in toroidal order:

    x, t, p, q : (C, N, 3)   position, unit tangent and the two unit axes of the cross-section (the finite size
                             frame: p radial, q = t x p) of C coils at N points each, s = i / N

The neighbour of the last coil is the first coil turned by one field period (2 pi / nfp) about the z axis.
`sample_frame` and `sample_frames` give these arrays for a FiniteSizeCoil and a FiniteSizeCoilSet.

    distance and factor    distance_and_orientation_factor, field_period_distance_and_factor,
                           minimum_allowed_distance                                            (jax, differentiable)
    a rotated frame        fourier_angle_basis, rotate_cross_section                           (jax, differentiable)
    full optimisation      optimize_rotation: the angle along every coil as a Fourier series, gradient based
    minimax                minimax_rotation: pointwise best angle, made continuous and smooth, no start frame
    intercoil-mesh frame   intercoil_mesh_vectors: normals of the triangle strips to the two neighbouring coils
    angle tools            angle_in_cross_section, unwrap_closed_angle, net_winding, filter_rotation_angle,
                           smooth_rotation, centroid_vectors, orient_outward                   (numpy)

A frame that one of these gives is a set of radial vectors p at the N points of a coil: RadialVectorFrame takes them
(FiniteSizeCoil.from_coil(coil, RadialVectorFrame, p)).

The orientation factor is for equal square cross-sections of side d centred on the centre lines. Flat-on, two
neighbours touch when d equals their distance. Turned against the line that joins them, each reaches further:
d / 2 times |u.p| + |u.q| along the unit direction u between the two points (1 flat-on, sqrt(2) corner-on). The factor
of a pair of points is the mean of this number over the two cross-sections, and d = distance / factor is the largest
side that fits at that pair.
'''
from typing import Optional, Tuple

import jax
import jax.numpy as jnp
import numpy as onp
from scipy.optimize import minimize

from .base_coil import FiniteSizeCoil
from .coilset import FiniteSizeCoilSet

QUARTER_TURN = onp.pi / 2  # a square cross-section repeats every quarter turn


# ---------------------------------------------------------------------------------------------------------- samples
def sample_frame(coil : FiniteSizeCoil, n_samples : int):
    '''
    (position, tangent, p, q) of a finite size coil at s = i / n_samples: four arrays (n_samples, 3).
    '''
    s    = jnp.arange(n_samples) / n_samples
    p, q = jnp.moveaxis(coil.finite_size_frame(s), -2, 0)
    return coil.position(s), coil.tangent(s), p, q


def sample_frames(coilset : FiniteSizeCoilSet, n_samples : int):
    '''
    (position, tangent, p, q) of every coil of a finite size coil set at s = i / n_samples: four arrays
    (n_coils, n_samples, 3).
    '''
    s    = jnp.arange(n_samples) / n_samples
    p, q = jnp.moveaxis(coilset.finite_size_frame(s), -2, 0)
    return coilset.position(s), coilset.tangent(s), p, q


def rotate_about_z(a, angle):
    '''
    Vectors (..., 3) turned about the z axis by `angle` (counterclockwise seen from +z).
    '''
    c, s = jnp.cos(angle), jnp.sin(angle)
    return jnp.stack([c * a[..., 0] - s * a[..., 1], s * a[..., 0] + c * a[..., 1], a[..., 2]], axis=-1)


def _next_coil(a, nfp):
    '''
    For every coil of a field period its next neighbour: (C, ...) -> (C, ...); the last one gets the first coil turned
    by one field period.
    '''
    return jnp.concatenate([a[1:], rotate_about_z(a[:1], 2.0 * jnp.pi / nfp)], axis=0)


# ------------------------------------------------------------------------------------------------ distance and factor
def partial_orientation_factor(u, p, q, smoothing = None):
    '''
    How far a square cross-section with the axes (p, q) reaches along the direction u, relative to its flat-on half
    width: |u.p| + |u.q| for u projected onto the plane of the cross-section, from 1 (flat-on) to sqrt(2) (corner-on).
    u need not be a unit vector and may have a component along the tangent.

    The factor has a kink at flat-on, its minimum. With smoothing = eps the absolute values |c| of the two components
    of the unit direction are replaced by sqrt(c^2 + eps^2), which is smooth and never smaller: the factor is then at
    most 2 eps too large (about eps at flat-on).
    '''
    up, uq = jnp.sum(u * p, axis=-1), jnp.sum(u * q, axis=-1)
    norm   = jnp.hypot(up, uq)
    if smoothing is None:
        return (jnp.abs(up) + jnp.abs(uq)) / norm
    return jnp.sqrt((up / norm) ** 2 + smoothing ** 2) + jnp.sqrt((uq / norm) ** 2 + smoothing ** 2)


def _nearest(displacement, distance, axis : int):
    '''
    Nearest point from the table of displacements (n, m, 3) and distances (n, m) between two sets of points.
    axis = 1: for every point of the first set its nearest point of the second; axis = 0: the other way round.
    Returns (distance, unit direction from the point to its nearest neighbour, index of the neighbour).
    '''
    near = jnp.argmin(distance, axis=axis)
    own  = jnp.arange(distance.shape[1 - axis])
    if axis == 1:
        nearest, direction = distance[own, near], displacement[own, near]
    else:
        nearest, direction = distance[near, own], -displacement[near, own]
    return nearest, direction / nearest[:, None], near


def distance_and_orientation_factor(x_a, p_a, q_a, x_b, p_b, q_b):
    '''
    Distance and orientation factor between two coils, for every point of both: the distance from the point to the
    nearest sample of the other coil, and the factor of that pair of points (see the module docstring).

    Parameters
    ----------
    x_a, p_a, q_a : jnp.ndarray [n_a, 3]
        Positions and cross-section axes of the first coil
    x_b, p_b, q_b : jnp.ndarray [n_b, 3]
        The same for the second coil

    Returns
    -------
    distance : jnp.ndarray [n_a + n_b]
        Distance of every point of a to its nearest point of b, then of every point of b to its nearest point of a
        (the nearest neighbour is not symmetric, so neither half alone is sure to hold the tightest pair)
    factor : jnp.ndarray [n_a + n_b]
        Orientation factor of the same pairs. distance / factor is the largest square side that fits at the pair.
    '''
    displacement = x_b[None, :, :] - x_a[:, None, :]
    distance     = jnp.linalg.norm(displacement, axis=-1)

    d_a, u_a, j = _nearest(displacement, distance, axis=1)  # u_a: from a to b
    f_a = 0.5 * (partial_orientation_factor(u_a, p_a, q_a) + partial_orientation_factor(-u_a, p_b[j], q_b[j]))

    d_b, u_b, i = _nearest(displacement, distance, axis=0)  # u_b: from b to a
    f_b = 0.5 * (partial_orientation_factor(-u_b, p_a[i], q_a[i]) + partial_orientation_factor(u_b, p_b, q_b))

    return jnp.concatenate([d_a, d_b]), jnp.concatenate([f_a, f_b])


def field_period_distance_and_factor(x, p, q, nfp):
    '''
    distance_and_orientation_factor of every coil of a field period with its next neighbour (the last coil with the
    first coil turned by one field period). By symmetry the other field periods repeat the same pairs.

    Parameters
    ----------
    x, p, q : jnp.ndarray [n_coils, n_samples, 3]
        Positions and cross-section axes of the coils of one field period, in toroidal order
    nfp : int
        Number of field periods

    Returns
    -------
    distance, factor : jnp.ndarray [n_coils, 2 * n_samples]
    '''
    pairs = _field_period_pairs(x, nfp)
    return pairs[0], _pair_factor(pairs, p, q, nfp)


def _nearest_pairs(x_a, x_b):
    '''
    The pairs of distance_and_orientation_factor without the factor: (distance, unit direction from a to b, index of
    the point of a, index of the point of b), each with n_a + n_b pairs.
    '''
    displacement = x_b[None, :, :] - x_a[:, None, :]
    distance     = jnp.linalg.norm(displacement, axis=-1)
    d_a, u_a, j  = _nearest(displacement, distance, axis=1)
    d_b, u_b, i  = _nearest(displacement, distance, axis=0)
    return (jnp.concatenate([d_a, d_b]), jnp.concatenate([u_a, -u_b]),
            jnp.concatenate([jnp.arange(x_a.shape[0]), i]), jnp.concatenate([j, jnp.arange(x_b.shape[0])]))


def _field_period_pairs(x, nfp):
    '''
    _nearest_pairs of every coil of a field period (a) with its next neighbour (b): [n_coils, 2 * n_samples] each.
    They depend on the positions only, not on the cross-sections.
    '''
    return jax.vmap(_nearest_pairs)(x, _next_coil(x, nfp))


def _pair_factor(pairs, p, q, nfp, smoothing = None):
    '''
    Orientation factor [n_coils, 2 * n_samples] of the pairs of _field_period_pairs for the cross-section axes (p, q).
    '''
    _, direction, own, other = pairs
    at = lambda a, index: jnp.take_along_axis(a, index[..., None], axis=1)
    p_next, q_next = _next_coil(p, nfp), _next_coil(q, nfp)
    return 0.5 * (partial_orientation_factor(direction, at(p, own), at(q, own), smoothing)
                  + partial_orientation_factor(direction, at(p_next, other), at(q_next, other), smoothing))


def minimum_allowed_distance(x, p, q, nfp):
    '''
    Largest side of an equal square cross-section, centred on every centre line, for which no two neighbouring coils
    overlap: the smallest distance / factor of field_period_distance_and_factor. It is larger than the smallest
    distance over the largest factor, which in general belong to different points.
    '''
    distance, factor = field_period_distance_and_factor(x, p, q, nfp)
    return jnp.min(distance / factor)


# ----------------------------------------------------------------------------------- rotation by an angle along a coil
def fourier_angle_basis(n_samples : int, n_modes : int):
    '''
    Basis of a real Fourier series of the rotation angle along a closed coil, at s = i / n_samples:
    1, cos(2 pi s), sin(2 pi s), ..., cos(2 pi n_modes s), sin(2 pi n_modes s). Shape (n_samples, 2 n_modes + 1);
    the angle is basis @ coefficients. Such an angle is periodic: it has no net winding.
    '''
    phase = 2.0 * jnp.pi * jnp.arange(n_samples) / n_samples
    cols  = [jnp.ones_like(phase)]
    for k in range(1, n_modes + 1):
        cols += [jnp.cos(k * phase), jnp.sin(k * phase)]
    return jnp.stack(cols, axis=1)


def rotate_cross_section(p_ref, q_ref, angle):
    '''
    The cross-section axes (p_ref, q_ref) (..., 3) turned by `angle` (...) about the tangent, from p_ref towards q_ref:
    p = cos p_ref + sin q_ref, q = cos q_ref - sin p_ref.
    '''
    c, s = jnp.cos(angle)[..., None], jnp.sin(angle)[..., None]
    return c * p_ref + s * q_ref, c * q_ref - s * p_ref


def allowed_distance_objective(coefficients, x, p_ref, q_ref, nfp, sharpness : Optional[float] = None):
    '''
    Minus the minimum allowed distance of a field period whose cross-sections are turned away from the reference axes
    by the angles fourier_angle_basis @ coefficients: what optimize_rotation minimises.

    Parameters
    ----------
    coefficients : jnp.ndarray [n_coils, 2 * n_modes + 1]
        Fourier coefficients of the rotation angle of every coil
    x, p_ref, q_ref : jnp.ndarray [n_coils, n_samples, 3]
        Positions and reference axes of the coils of one field period
    nfp : int
        Number of field periods
    sharpness : float, optional
        None: the true value, -min(distance / factor). It has a kink wherever the tightest pair changes and wherever
        a cross-section is flat-on to its pair, which stalls a gradient based optimiser. A number (dimensionless): the
        smooth surrogate logsumexp(-k * distance / factor) / k with k = sharpness / (smallest distance), to which
        every pair within about 1 / sharpness of the tightest contributes a gradient, and with the factor smoothed
        over an angle of 1 / sharpness (partial_orientation_factor). The surrogate is never below the true value.
    '''
    return _allowed_distance_objective(coefficients, _field_period_pairs(x, nfp), p_ref, q_ref, nfp, sharpness)


def _allowed_distance_objective(coefficients, pairs, p_ref, q_ref, nfp, sharpness = None):
    n_modes  = (coefficients.shape[-1] - 1) // 2
    angle    = coefficients @ fourier_angle_basis(p_ref.shape[1], n_modes).T
    p, q     = rotate_cross_section(p_ref, q_ref, angle)
    distance = pairs[0]
    if sharpness is None:
        return -jnp.min(distance / _pair_factor(pairs, p, q, nfp))
    allowed = (distance / _pair_factor(pairs, p, q, nfp, 1.0 / sharpness)).ravel()
    scale   = sharpness / jnp.min(distance)
    return jax.scipy.special.logsumexp(-scale * allowed) / scale


_surrogate_value_and_grad = jax.jit(jax.value_and_grad(_allowed_distance_objective))


def optimize_rotation(x, p_ref, q_ref, nfp, n_modes : int = 4, sharpness = 100.0, start = None, options = None,
                      limit : Optional[float] = None):
    '''
    Rotation angles of the cross-sections of the coils of one field period that maximise the minimum allowed distance:
    a Fourier series of the angle per coil on top of the reference axes, optimised with L-BFGS-B on the smooth
    surrogate of allowed_distance_objective.

    The surrogate is smooth, so the optimiser ends at a stationary point of it. That point lies a little below the
    true optimum, which has cross-sections exactly flat-on to a neighbour, where the surrogate is rounded: for twelve
    equally spaced rings by 3e-4 of the distance with sharpness 400. A sequence of sharpnesses, from blunt to sharp,
    each optimisation started from the result of the one before, with tight tolerances
    (options = dict(ftol=1e-15, gtol=1e-9, maxiter=20000, maxfun=200000)), closes most of this gap (5e-5 for
    (50, 100, 400, 2000)), for many times the iterations.

    Parameters
    ----------
    x, p_ref, q_ref : array [n_coils, n_samples, 3]
        Positions and reference axes of the coils of one field period (typically the rotation minimized frame, which
        has no net twist)
    nfp : int
        Number of field periods
    n_modes : int
        Number of harmonics of the angle of every coil
    sharpness : float or sequence of float
        Sharpness of the surrogate (dimensionless, see allowed_distance_objective), or the sharpnesses of successive
        optimisations
    start : array [n_coils, 2 * n_modes + 1], optional
        Start coefficients; default zero (the reference axes)
    options : dict, optional
        Options of scipy's L-BFGS-B (ftol, gtol, maxiter, maxfun); default: scipy's
    limit : float, optional
        Largest angle [rad] by which a cross-section may turn from the reference axes: every coefficient is kept
        within limit / (2 * n_modes + 1), so the angle, a sum of 2 * n_modes + 1 terms, stays within the limit (it
        usually stays well below). Without a limit the angle is free: the allowed distance repeats with every
        quarter turn, and the optimum found can turn a cross-section by many turns along a coil.

    Returns
    -------
    coefficients : onp.ndarray [n_coils, 2 * n_modes + 1]
        The angle of coil k is fourier_angle_basis(n_samples, n_modes) @ coefficients[k]; rotate_cross_section gives
        the axes and minimum_allowed_distance the (true) distance reached.
    '''
    x, p_ref, q_ref = (jnp.asarray(a) for a in (x, p_ref, q_ref))
    shape = (x.shape[0], 2 * n_modes + 1)
    start = onp.zeros(shape) if start is None else onp.asarray(start, dtype=float).reshape(shape)
    pairs = _field_period_pairs(x, nfp)  # they do not change while the cross-sections turn
    if not float(jnp.min(pairs[0])) > 0.0:
        raise ValueError("neighbouring coils touch: the orientation towards a neighbour is undefined")

    bounds = None if limit is None else [(-limit / shape[1], limit / shape[1])] * start.size
    flat = start.ravel()
    for sharp in onp.atleast_1d(onp.asarray(sharpness, dtype=float)):

        def objective(flat, sharp=sharp):
            value, grad = _surrogate_value_and_grad(jnp.asarray(flat).reshape(shape), pairs, p_ref, q_ref, nfp, sharp)
            return float(value), onp.asarray(grad, dtype=onp.float64).ravel()

        flat = minimize(objective, flat, jac=True, method="L-BFGS-B", bounds=bounds, options=options).x
    return flat.reshape(shape)


# ------------------------------------------------------------------------------------------------------- angle tools
def angle_in_cross_section(v, p_ref, q_ref):
    '''
    Angle of the vectors v (..., 3) in the plane of the axes (p_ref, q_ref), from p_ref towards q_ref, in (-pi, pi].
    For p = cos p_ref + sin q_ref (rotate_cross_section) it is the rotation angle.
    '''
    return onp.arctan2(onp.sum(v * q_ref, axis=-1), onp.sum(v * p_ref, axis=-1))


def unwrap_closed_angle(raw_angle, remove_ramp : bool = False) -> Tuple[onp.ndarray, int]:
    '''
    Unwrap the rotation angle (n,) of a closed coil, sampled at s = i / n, including the step back to the first sample.

    Returns (angle, winding): the unwrapped angle and the net number of full turns over the closed loop. With
    remove_ramp the ramp 2 pi winding s is subtracted, which leaves a periodic angle.
    '''
    raw_angle = onp.asarray(raw_angle)
    unwrapped = onp.unwrap(onp.concatenate([raw_angle, raw_angle[:1]]))
    winding   = int(onp.round((unwrapped[-1] - unwrapped[0]) / (2 * onp.pi)))
    angle     = unwrapped[:-1]
    if remove_ramp:
        angle = angle - 2 * onp.pi * winding * onp.arange(len(angle)) / len(angle)
    return angle, winding


def net_winding(p, p_ref, q_ref) -> int:
    '''
    Net number of full turns that the axis p (n, 3) makes about the tangent over the closed coil, relative to the
    reference axes (p_ref, q_ref). Relative to the rotation minimized frame a nonzero value means that the
    cross-section makes full turns, which cannot be wound layer by layer.
    '''
    return unwrap_closed_angle(angle_in_cross_section(onp.asarray(p), onp.asarray(p_ref), onp.asarray(q_ref)))[1]


def filter_rotation_angle(raw_angle, n_modes : int, weights = None, remove_ramp : bool = True):
    '''
    Keep n_modes harmonics of the rotation angle (n,) of a closed coil: a least-squares fit, optionally weighted per
    sample (weights (n,) >= 0). The result is periodic, so it has no net winding. A net winding k of the input is
    removed evenly along the coil when remove_ramp is set (the ramp 2 pi k s is subtracted before the fit), else the
    fit approximates the jump at the closure, which concentrates the counter-rotation near s = 0.
    '''
    angle, _ = unwrap_closed_angle(raw_angle, remove_ramp)
    design   = onp.asarray(fourier_angle_basis(len(angle), n_modes))
    lhs, rhs = design, angle
    if weights is not None:
        root     = onp.sqrt(onp.asarray(weights))
        lhs, rhs = design * root[:, None], angle * root
    return design @ onp.linalg.lstsq(lhs, rhs, rcond=None)[0]


def smooth_rotation(p, p_ref, q_ref, n_modes : Optional[int] = None, remove_ramp : bool = True):
    '''
    The axis p (n, 3) of a closed coil expressed as a rotation away from the reference axes (p_ref, q_ref), with the
    net winding removed and, for n_modes not None, only n_modes harmonics of the angle kept (filter_rotation_angle).
    Returns the new p (n, 3). With n_modes None and remove_ramp False it returns p as it is.
    '''
    raw = angle_in_cross_section(onp.asarray(p), onp.asarray(p_ref), onp.asarray(q_ref))
    if n_modes is None:
        angle, _ = unwrap_closed_angle(raw, remove_ramp)
    else:
        angle = filter_rotation_angle(raw, n_modes, remove_ramp=remove_ramp)
    return onp.asarray(rotate_cross_section(jnp.asarray(p_ref), jnp.asarray(q_ref), jnp.asarray(angle))[0])


def centroid_vectors(x, t, centre = None):
    '''
    The outward direction at every point of a coil (n, 3): from the centre (default: the mean of the points) to the
    point, projected onto the plane normal to the unit tangent t. The radial vector of the CentroidFrame.
    '''
    x, t    = onp.asarray(x), onp.asarray(t)
    outward = x - (x.mean(axis=0) if centre is None else onp.asarray(centre))
    outward = outward - onp.sum(outward * t, axis=-1, keepdims=True) * t
    return outward / onp.linalg.norm(outward, axis=-1, keepdims=True)


def orient_outward(x, t, p, centre = None):
    '''
    The orientation convention on average: +p is the outer side of the coil. Returns (p or -p, mean cosine between
    the given p and the outward direction of centroid_vectors); -p when that mean is negative. A turn by half a turn
    does not change the net winding.
    '''
    mean_cosine = float(onp.mean(onp.sum(onp.asarray(p) * centroid_vectors(x, t, centre), axis=-1)))
    return (onp.asarray(p) if mean_cosine >= 0 else -onp.asarray(p)), mean_cosine


# ------------------------------------------------------------------------------------------------------------ minimax
def tightness_weight(distance, d_min : float, cutoff_factor : float):
    '''
    Weight of a pair of points by how tight it is: from 1 at the smallest distance d_min down to 0 at
    cutoff_factor * d_min, linear, clipped to [0, 1].
    '''
    return onp.clip((cutoff_factor * d_min - distance) / ((cutoff_factor - 1.0) * d_min), 0.0, 1.0)


def _wrap_to_half_quarter(a):
    return onp.mod(a + QUARTER_TURN / 2, QUARTER_TURN) - QUARTER_TURN / 2


def _interpolated_closed_angle(optimal_angle, weight, base_angle, threshold : float = 0.01):
    '''
    One continuous, closed angle from a pointwise optimal angle that is defined only up to quarter turns. Only the
    points with weight > threshold constrain it. Unwrapping them leaves the connection across every free stretch open
    by whole quarter turns; the leftover is put into the widest free stretch, and the free stretches are bridged by
    linear interpolation. The quarter turn of the whole is the one nearest to base_angle (weighted mean). Without a
    constrained point the result is base_angle.
    '''
    n   = len(optimal_angle)
    idx = onp.where(weight > threshold)[0]
    if idx.size == 0:
        return base_angle.copy()
    angle = onp.unwrap(optimal_angle[idx], period=QUARTER_TURN)
    w     = weight[idx]
    angle = angle + QUARTER_TURN * onp.round(onp.sum(w * (base_angle[idx] - angle)) / onp.sum(w) / QUARTER_TURN)

    drift  = angle[-1] + _wrap_to_half_quarter(optimal_angle[idx[0]] - optimal_angle[idx[-1]]) - angle[0]
    gaps   = onp.concatenate([onp.diff(idx), [idx[0] + n - idx[-1]]])
    widest = int(onp.argmax(gaps))
    if widest < len(idx) - 1:
        angle[widest + 1:] -= QUARTER_TURN * onp.round(drift / QUARTER_TURN)

    query = onp.arange(n)
    return onp.interp(onp.where(query < idx[0], query + n, query),
                      onp.concatenate([idx, [idx[0] + n]]), onp.concatenate([angle, [angle[0]]]))


class _PairTable:
    '''
    The nearest pairs between a coil and one neighbour, which do not change while the cross-sections turn: pairs that
    start at the coil ("out": distance, direction coil -> neighbour, index of the neighbour's point) and pairs that
    start at the neighbour and land on the coil ("in": distance, direction neighbour -> coil, index of the coil's
    point), each with the coil's own partial factor for every candidate angle (n_angles, n_pairs).
    '''

    def __init__(self, x, p_ref, q_ref, x_other, candidates):
        displacement = x_other[None, :, :] - x[:, None, :]
        distance     = onp.linalg.norm(displacement, axis=-1)
        j = onp.argmin(distance, axis=1)
        own = onp.arange(x.shape[0])
        self.d_out, self.j_near = distance[own, j], j
        self.u_out = displacement[own, j] / self.d_out[:, None]
        m = onp.argmin(distance, axis=0)
        other = onp.arange(x_other.shape[0])
        self.d_in, self.m_near = distance[m, other], m
        self.u_in = -displacement[m, other] / self.d_in[:, None]
        self.own_factor_out = self._candidate_factor(candidates, angle_in_cross_section(self.u_out, p_ref, q_ref))
        self.own_factor_in  = self._candidate_factor(candidates, angle_in_cross_section(-self.u_in, p_ref[m], q_ref[m]))

    @staticmethod
    def _candidate_factor(candidates, flat_on):
        delta = candidates[:, None] - flat_on
        return onp.abs(onp.cos(delta)) + onp.abs(onp.sin(delta))


def _partial_factor(u, p, q):
    up, uq = onp.sum(u * p, axis=-1), onp.sum(u * q, axis=-1)
    return (onp.abs(up) + onp.abs(uq)) / onp.hypot(up, uq)


def _candidate_thickness(tables, neighbour_axes):
    '''
    (n_angles, n_points): for every candidate angle of every point of a coil the smallest distance / factor over the
    pairs the point takes part in. neighbour_axes: (p, q) of every neighbour's present cross-section, or None for
    neighbours that face flat-on (factor 1).
    '''
    result = onp.full(tables[0].own_factor_out.shape, onp.inf)
    for k, t in enumerate(tables):
        if neighbour_axes is None:
            other_out = other_in = 1.0
        else:
            p_j, q_j  = neighbour_axes[k]
            other_out = _partial_factor(-t.u_out, p_j[t.j_near], q_j[t.j_near])
            other_in  = _partial_factor(t.u_in, p_j, q_j)
        result = onp.minimum(result, t.d_out / ((t.own_factor_out + other_out) / 2))
        onp.minimum.at(result, (slice(None), t.m_near), t.d_in / ((t.own_factor_in + other_in) / 2))
    return result


def minimax_rotation(x, p_ref, q_ref, nfp, n_modes : int = 6, n_sweeps : int = 12, focus : float = 30.0,
                     damping : float = 0.5, cutoff_factor : float = float(onp.sqrt(2.0)), weight_floor : float = 0.03,
                     n_angles : int = 90, remove_ramp : bool = True, centre = None):
    '''
    Rotation angles of the cross-sections of the coils of one field period without an optimiser and without a start
    frame: where neighbours are close, every point takes the angle that leaves the most room.

    1. Every point of every coil tries n_angles angles over a quarter turn and keeps the one with the largest
       distance / factor over the nearest pairs it takes part in (pairs that start at it, and pairs from a neighbour
       that land on it). In the first pass the neighbours are taken as flat-on.
    2. These angles are defined up to quarter turns. They are unwrapped along the tight stretches (weight from
       tightness_weight with cutoff_factor), the free stretches are bridged by linear interpolation, and the leftover
       quarter turns go into the widest free stretch, so that the angle is closed.
    3. The angle is projected onto n_modes harmonics, weighted with the tightness plus weight_floor.
    4. n_sweeps Gauss-Seidel sweeps over the coils solve every coil again against the present frames of its
       neighbours, move `damping` of the way, and project again; the weight of a point is now its tightness times
       exp(-focus (d - d_min) / d_min), d the distance / factor it reaches, so that the points that set the minimum
       lead the fit.

    The quarter turn of every coil as a whole is the one that brings +p nearest to the outward direction
    (centroid_vectors), so the result does not depend on anything but the coils: with a rectangular cross-section or a
    casing that differs from side to side the quarter turn matters. weight_floor trades room for twist (smaller: more
    room, more turns of the cross-section along the coil).

    Parameters
    ----------
    x, p_ref, q_ref : array [n_coils, n_samples, 3]
        Positions and reference axes (the rotation minimized frame, without net twist) of the coils of one field
        period, in toroidal order. Needs at least two coils or two field periods.
    nfp : int
        Number of field periods
    centre : array [n_coils, 3], optional
        Centre of every coil, for the outward direction; default: the mean of its points

    Returns
    -------
    angle : onp.ndarray [n_coils, n_samples]
        Rotation angle of every cross-section away from the reference axes; rotate_cross_section gives the axes.
    '''
    x, p_ref, q_ref = (onp.asarray(a, dtype=float) for a in (x, p_ref, q_ref))
    n_coils = x.shape[0]
    if n_coils * nfp < 2:
        raise ValueError("minimax_rotation needs a neighbour: at least two coils or two field periods")
    period     = 2.0 * onp.pi / nfp
    candidates = onp.arange(n_angles) * (QUARTER_TURN / n_angles)
    tangent    = onp.cross(p_ref, q_ref)
    base_angle = [onp.unwrap(angle_in_cross_section(
        centroid_vectors(x[c], tangent[c], None if centre is None else centre[c]), p_ref[c], q_ref[c]))
        for c in range(n_coils)]

    def turned(a, k):
        return onp.asarray(rotate_about_z(jnp.asarray(a), k * period))

    # the two neighbours of coil c: (coil, number of field periods it is turned by)
    neighbours = [[((c - 1) % n_coils, -1 if c == 0 else 0), ((c + 1) % n_coils, 1 if c == n_coils - 1 else 0)]
                  for c in range(n_coils)]
    tables = [[_PairTable(x[c], p_ref[c], q_ref[c], turned(x[j], k), candidates) for j, k in neighbours[c]]
              for c in range(n_coils)]
    d_min = min(float(t.d_out.min()) for coil_tables in tables for t in coil_tables)
    if not d_min > 0.0:
        raise ValueError("neighbouring coils touch: the orientation towards a neighbour is undefined")
    tight = [sum(tightness_weight(t.d_out, d_min, cutoff_factor) for t in coil_tables) for coil_tables in tables]

    def axes(c, k, angles):
        cos, sin = onp.cos(angles[c])[:, None], onp.sin(angles[c])[:, None]
        return turned(cos * p_ref[c] + sin * q_ref[c], k), turned(cos * q_ref[c] - sin * p_ref[c], k)

    def thickness(c, angles):
        return _candidate_thickness(tables[c], None if angles is None else [axes(j, k, angles) for j, k in neighbours[c]])

    def reached(sweep, angle):
        index = onp.round(onp.mod(angle, QUARTER_TURN) / (QUARTER_TURN / n_angles)).astype(int) % n_angles
        return sweep[index, onp.arange(len(angle))]

    def project(target, pull):
        return filter_rotation_angle(target, n_modes, weights=weight_floor + pull, remove_ramp=remove_ramp)

    angles = []
    for c in range(n_coils):
        optimal = candidates[onp.argmax(thickness(c, None), axis=0)]
        angles.append(project(_interpolated_closed_angle(optimal, tight[c], base_angle[c]), tight[c]))

    for _ in range(n_sweeps):
        t_min = min(reached(thickness(c, angles), angles[c]).min() for c in range(n_coils))
        for c in range(n_coils):
            sweep   = thickness(c, angles)
            current = angles[c]
            optimal = current + _wrap_to_half_quarter(candidates[onp.argmax(sweep, axis=0)] - current)
            step    = damping * onp.clip(tight[c], 0.0, 1.0)
            angles[c] = project(current + step * (optimal - current),
                                tight[c] * onp.exp(-focus * (reached(sweep, current) - t_min) / t_min))
    return onp.stack(angles)


# ------------------------------------------------------------------------------------------------ intercoil-mesh frame
def triangulate_between_polylines(polyline_a, polyline_b):
    '''
    Triangle strip between two closed polylines that run the same way round (n_a, 3) and (n_b, 3), without repeated
    end point: a greedy walk that starts at the first point of a and its nearest point of b, and at every step
    advances the polyline that gives the shorter diagonal. All points are kept.

    Returns (points [n_a + n_b, 3]: a then b, triangles [n_a + n_b, 3]).
    '''
    a, b = onp.asarray(polyline_a, dtype=float), onp.asarray(polyline_b, dtype=float)
    n_a, n_b = a.shape[0], b.shape[0]
    ia, ib   = 0, int(onp.argmin(onp.linalg.norm(b - a[0], axis=1)))
    count_a, count_b, triangles = 0, 0, []
    while count_a < n_a or count_b < n_b:
        ia_next, ib_next = (ia + 1) % n_a, (ib + 1) % n_b
        if count_a >= n_a:
            advance_b = True
        elif count_b >= n_b:
            advance_b = False
        else:
            advance_b = onp.linalg.norm(a[ia] - b[ib_next]) < onp.linalg.norm(b[ib] - a[ia_next])
        if advance_b:
            triangles.append([ia, n_a + ib, n_a + ib_next])
            ib, count_b = ib_next, count_b + 1
        else:
            triangles.append([ia, n_a + ib, ia_next])
            ia, count_a = ia_next, count_a + 1
    return onp.vstack([a, b]), onp.array(triangles, dtype=int)


def _vertex_normals(points, triangles, away_from, first : int, n : int):
    '''
    Sum of the unit normals of the triangles at each of the n points first .. first + n - 1, and their number; every
    normal is turned to point away from the point `away_from`.
    '''
    p0, p1, p2 = points[triangles[:, 0]], points[triangles[:, 1]], points[triangles[:, 2]]
    normal = onp.cross(p1 - p0, p2 - p0)
    normal = normal / onp.linalg.norm(normal, axis=-1, keepdims=True)
    sign   = onp.sign(onp.sum(normal * ((p0 + p1 + p2) / 3.0 - away_from), axis=-1))
    normal = normal * onp.where(sign == 0, 1.0, sign)[:, None]
    total, count = onp.zeros((n, 3)), onp.zeros(n)
    for corner in range(3):
        local = triangles[:, corner] - first
        own   = (local >= 0) & (local < n)
        onp.add.at(total, local[own], normal[own])
        onp.add.at(count, local[own], 1.0)
    return total, count


def intercoil_mesh_vectors(x, t, nfp, centre = None):
    '''
    Radial vectors of the intercoil-mesh frame for the coils of one field period: at every point of a coil the mean of
    the normals of the triangles that meet there, of the two strips (triangulate_between_polylines) that join the
    centre line to those of the previous and the next coil. Every normal points away from the coil's centre. The
    result is made perpendicular to the tangent and has unit length.

    The side of the cross-section that faces a neighbour is then about parallel to the surface through the coils,
    which is what a structure between the coils needs. The vectors can have a net winding relative to the rotation
    minimized frame: smooth_rotation removes it.

    Parameters
    ----------
    x, t : array [n_coils, n_samples, 3]
        Positions and unit tangents of the coils of one field period, in toroidal order
    nfp : int
        Number of field periods
    centre : array [n_coils, 3], optional
        Centre of every coil; default: the mean of its points

    Returns
    -------
    p : onp.ndarray [n_coils, n_samples, 3]
    '''
    x, t = onp.asarray(x, dtype=float), onp.asarray(t, dtype=float)
    n_coils, n = x.shape[0], x.shape[1]
    if n_coils * nfp < 2:
        raise ValueError("intercoil_mesh_vectors needs a neighbour: at least two coils or two field periods")
    period = 2.0 * onp.pi / nfp
    before = onp.asarray(rotate_about_z(jnp.asarray(x[-1]), -period))  # the coil before the first one
    after  = onp.asarray(rotate_about_z(jnp.asarray(x[0]), period))  # the coil after the last one
    chain  = [before, *x, after]
    strips = [triangulate_between_polylines(chain[k], chain[k + 1]) for k in range(n_coils + 1)]
    result = onp.empty_like(x)
    for c in range(n_coils):
        middle = x[c].mean(axis=0) if centre is None else onp.asarray(centre[c])
        total_prev, count_prev = _vertex_normals(*strips[c], middle, n, n)  # this coil is the second polyline
        total_next, count_next = _vertex_normals(*strips[c + 1], middle, 0, n)  # this coil is the first polyline
        v = (total_prev + total_next) / (count_prev + count_next)[:, None]
        v = v - onp.sum(v * t[c], axis=-1, keepdims=True) * t[c]
        result[c] = v / onp.linalg.norm(v, axis=-1, keepdims=True)
    return result
