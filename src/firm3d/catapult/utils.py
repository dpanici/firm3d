__all__ = []


import sys

import numpy as np

__all__ = ["boozer_interpolant", "cartesian_interpolant"]


def boozer_interpolant(
    field, nfp, ns, ntheta, nzeta, vacuum=False, dtype=np.float64, stellsym=True
):
    r"""
    Set up a Boozer vacuum interpolant for tracing.

    Args:
        field: BoozerMagneticField object
        nfp: Integer, number of field periods in the device
        n_meta_grid_pts: Integer, number of cells in s, theta, zeta
            to use for interpolation
        stellsym: If True, only theta in [0, pi] is tabulated, and the kernel
            maps theta in (pi, 2 pi) onto it by stellarator symmetry. If False,
            theta covers [0, 2 pi] with ``2 * ntheta`` cells, so the resolution
            in theta is the same.

    Returns:
        srange : (s_start, s_end, number of grid points in s for interpolation)
        trange : same as srange, but for theta
        zrange : same as srange, but for zeta
        cell_quad_pts : The interpolant data. Each row is a point in the grid,
            data is stored in columns modB, dmodBds, dmodBdtheta, dmodBdzeta, G, iota
        maximum observed J at grid points, useful for rejection sampling
    """
    srange = (0, 1.0, 3 * ns + 1)
    if stellsym:
        trange = (0, np.pi, 3 * ntheta + 1)
    else:
        trange = (0, 2 * np.pi, 3 * (2 * ntheta) + 1)
    zrange = (0, 2 * np.pi / nfp, 3 * nzeta + 1)

    s_grid = np.linspace(srange[0], srange[1], srange[2])
    theta_grid = np.linspace(trange[0], trange[1], trange[2])
    zeta_grid = np.linspace(zrange[0], zrange[1], zrange[2])

    quad_pts = np.empty((srange[2] * trange[2] * zrange[2], 3))
    for i in range(srange[2]):
        for j in range(trange[2]):
            for k in range(zrange[2]):
                quad_pts[trange[2] * zrange[2] * i + zrange[2] * j + k, :] = [
                    s_grid[i],
                    theta_grid[j],
                    zeta_grid[k],
                ]

    field.set_points(quad_pts)

    # Quantities to interpolate
    G = field.G()
    I = field.I()
    iota = field.iota()
    modB = field.modB()
    modB_derivs = field.modB_derivs()

    if vacuum:
        # Vacuum approximation: G=const, I=0, K=0
        quad_info = np.hstack((modB, modB_derivs, G, iota))

    else:
        # Full guiding center equations: include I and K
        dGds = field.dGds()
        dIds = field.dIds()
        K = field.K()
        K_derivs = field.K_derivs()
        quad_info = np.hstack((modB, modB_derivs, G, dGds, I, dIds, iota, K, K_derivs))

    # calculate max J for sampling
    J = (G + iota * I) / (modB**2)

    # reorder for device memory acceesses
    # print("reordering interpolant data from device accesses")
    s_ncells = int((srange[2] - 1) / 3)
    t_ncells = int((trange[2] - 1) / 3)
    z_ncells = int((zrange[2] - 1) / 3)

    n_windows = s_ncells * t_ncells * z_ncells

    cell_quad_pts = np.empty((n_windows, quad_info.shape[1], 64))

    for cell_s in range(s_ncells):
        for cell_t in range(t_ncells):
            for cell_z in range(z_ncells):
                window_id = cell_s * t_ncells * z_ncells + cell_t * z_ncells + cell_z

                # iterate over spline locations for this cell
                window = np.empty((64, quad_info.shape[1]))
                for i in range(4):
                    for j in range(4):
                        for k in range(4):
                            row_idx = 16 * i + 4 * j + k
                            window[row_idx, :] = quad_info[
                                trange[2] * zrange[2] * (3 * cell_s + i)
                                + zrange[2] * (3 * cell_t + j)
                                + 3 * cell_z
                                + k,
                                :,
                            ]

                # tranpose each window independently
                cell_quad_pts[window_id, :, :] = window.T

    cell_quad_pts = np.ascontiguousarray(cell_quad_pts)
    return srange, trange, zrange, cell_quad_pts.astype(dtype), np.max(J)


def boozer_saw_interpolant(field, nfp, ns, ntheta, nzeta, dtype=np.float64):
    r"""
    Set up a Boozer vacuum interpolant for tracing.

    Args:
        field: BoozerMagneticField object
        nfp: Integer, number of field periods in the device
        n_meta_grid_pts: Integer, number of cells in s, theta, zeta
            to use for interpolation

    Returns:
        srange : (s_start, s_end, number of grid points in s for interpolation)
        trange : same as srange, but for theta
        zrange : same as srange, but for zeta
        cell_quad_pts : The interpolant data. Each row is a point in the grid,
            data is stored in columns
            modB, dmodBds, dmodBdtheta, dmodBdzeta, G, dGds, I, dIds, iota, diotads
        maximum observed J at grid points, useful for rejection sampling
    """

    srange = (0, 1.0, 3 * ns + 1)
    trange = (0, np.pi, 3 * ntheta + 1)
    zrange = (0, 2 * np.pi / nfp, 3 * nzeta + 1)

    s_grid = np.linspace(srange[0], srange[1], srange[2])
    theta_grid = np.linspace(trange[0], trange[1], trange[2])
    zeta_grid = np.linspace(zrange[0], zrange[1], zrange[2])

    quad_pts = np.empty((srange[2] * trange[2] * zrange[2], 3))
    for i in range(srange[2]):
        for j in range(trange[2]):
            for k in range(zrange[2]):
                quad_pts[trange[2] * zrange[2] * i + zrange[2] * j + k, :] = [
                    s_grid[i],
                    theta_grid[j],
                    zeta_grid[k],
                ]

    field.set_points(quad_pts)

    # Quantities to interpolate
    G = field.G()
    iota = field.iota()
    modB = field.modB()
    modB_derivs = field.modB_derivs()
    dGds = field.dGds()
    I = field.I()
    dIds = field.dIds()
    diotads = field.diotads()
    quad_info = np.hstack((modB, modB_derivs, G, dGds, I, dIds, iota, diotads))

    # calculate max J for sampling
    I = field.I()
    J = (G + iota * I) / (modB**2)

    # reorder for device memory acceesses
    # print("reordering interpolant data from device accesses")
    s_ncells = int((srange[2] - 1) / 3)
    t_ncells = int((trange[2] - 1) / 3)
    z_ncells = int((zrange[2] - 1) / 3)
    n_windows = s_ncells * t_ncells * z_ncells

    cell_quad_pts = np.empty((n_windows, quad_info.shape[1], 64))

    for cell_s in range(s_ncells):
        for cell_t in range(t_ncells):
            for cell_z in range(z_ncells):
                window_id = cell_s * t_ncells * z_ncells + cell_t * z_ncells + cell_z

                # iterate over spline locations for this cell
                window = np.empty((64, quad_info.shape[1]))
                for i in range(4):
                    for j in range(4):
                        for k in range(4):
                            row_idx = 16 * i + 4 * j + k
                            window[row_idx, :] = quad_info[
                                trange[2] * zrange[2] * (3 * cell_s + i)
                                + zrange[2] * (3 * cell_t + j)
                                + 3 * cell_z
                                + k,
                                :,
                            ]

                # tranpose each window independently
                cell_quad_pts[window_id, :, :] = window.T

    cell_quad_pts = np.ascontiguousarray(cell_quad_pts)
    return srange, trange, zrange, cell_quad_pts.astype(dtype), np.max(J)


def _is_desc_field(field):
    """
    Whether field is a DESC magnetic field. DESC is not imported to find out:
    a DESC field cannot exist unless DESC has been imported already.
    """
    desc_fields = sys.modules.get("desc.magnetic_fields")
    return desc_fields is not None and isinstance(field, desc_fields._MagneticField)


def _desc_grid(rrange, phirange, zrange):
    """
    Check the grid a DESC field is tabulated on; return it as three
    (start, end, n_cells) tuples.
    """
    given = {"rrange": rrange, "phirange": phirange, "zrange": zrange}
    missing = [name for name, value in given.items() if value is None]
    if missing:
        raise ValueError(
            "a DESC field has no grid of its own to be tabulated on; pass "
            f"{', '.join(missing)} as (start, end, n_cells), to "
            "CatapultCartesianField"
        )
    grid = []
    for name, value in given.items():
        if len(value) != 3:
            raise ValueError(f"{name} must be (start, end, n_cells), got {value}")
        start, end, n_cells = value
        if not end > start or int(n_cells) != n_cells or n_cells < 1:
            raise ValueError(
                f"{name} must be (start, end, n_cells) with end > start and a "
                f"positive integer n_cells, got {value}"
            )
        grid.append((float(start), float(end), int(n_cells)))
    phi_start, phi_end, _ = grid[1]
    n_periods = 2 * np.pi / phi_end
    if phi_start != 0 or abs(n_periods - round(n_periods)) > 1e-9:
        raise ValueError(
            "phirange must cover one field period, (0, 2 pi / nfp, n_cells): the "
            f"tracer folds every toroidal angle into it, got {phirange}"
        )
    return grid


def _desc_B_and_jacobian(field, rphiz, source_grid=None, chunk_size=None):
    r"""
    B of a DESC field at the cylindrical points rphiz, in physical components
    :math:`(B_R, B_\phi, B_Z)`, and its Jacobian ``J[:, i, j]``, the derivative
    of component i with respect to coordinate j of :math:`(R, \phi, Z)`. Both
    come from JAX forward-mode differentiation of the field's own
    ``compute_magnetic_field``, one point at a time, in chunks of chunk_size
    points (default 1000).
    """
    import jax
    import jax.numpy as jnp
    from desc.batching import vmap_chunked

    if chunk_size is None:
        chunk_size = 1000

    def B_at(point):
        B = field.compute_magnetic_field(
            point[None, :], basis="rpz", source_grid=source_grid
        )[0]
        return B, B

    jac, B = vmap_chunked(jax.jacfwd(B_at, has_aux=True), chunk_size=chunk_size)(
        jnp.asarray(rphiz)
    )
    return np.array(B), np.array(jac)


def _GradAbsB_from_jacobian(B, jac, R):
    r"""
    :math:`\nabla |B|` in physical cylindrical components,
    :math:`(\partial_R |B|, R^{-1} \partial_\phi |B|, \partial_Z |B|)`, as
    simsopt's ``GradAbsB_cyl`` returns it, from B and its Jacobian.
    """
    GradAbsB = np.einsum("ni,nij->nj", B, jac) / np.linalg.norm(B, axis=1)[:, None]
    # the Jacobian differentiates with respect to phi itself
    GradAbsB[:, 1] /= R
    return GradAbsB


def _curlB_from_jacobian(B, jac, R):
    r"""
    :math:`\nabla \times B` in physical cylindrical components, from B and
    its Jacobian ``J[:, i, j]`` with respect to :math:`(R, \phi, Z)`:

    * :math:`R^{-1} \partial_\phi B_Z - \partial_Z B_\phi`,
    * :math:`\partial_Z B_R - \partial_R B_Z`,
    * :math:`\partial_R B_\phi + B_\phi / R - R^{-1} \partial_\phi B_R`.
    """
    return np.column_stack(
        (
            jac[:, 2, 1] / R - jac[:, 1, 2],
            jac[:, 0, 2] - jac[:, 2, 0],
            jac[:, 1, 0] + B[:, 1] / R - jac[:, 0, 1] / R,
        )
    )


def _desc_B_and_GradAbsB(field, rphiz, source_grid=None, chunk_size=None):
    """B and grad|B| of a DESC field, as simsopt's B_cyl and GradAbsB_cyl."""
    B, jac = _desc_B_and_jacobian(field, rphiz, source_grid, chunk_size)
    return B, _GradAbsB_from_jacobian(B, jac, rphiz[:, 0])


def cartesian_interpolant(
    field,
    surface_classifier,
    flux_label=None,
    dtype=np.float64,
    rrange=None,
    phirange=None,
    zrange=None,
    source_grid=None,
    chunk_size=None,
    vacuum=True,
):
    r"""
    Set up a Cartesian (cylindrical) interpolant for GPU tracing.

    Args:
        field: The magnetic field, either a simsopt InterpolatedField in
            cylindrical coordinates, which is tabulated on its own grid (its
            ``r_range``, ``phi_range`` and ``z_range``), or a DESC
            ``_MagneticField``, which is tabulated on the grid given by
            rrange, phirange and zrange.
        surface_classifier: SurfaceClassifier object used to evaluate the
            signed distance to the plasma boundary at each grid point.
        flux_label: Optional callable mapping an ``(N, 3)`` array of
            cylindrical points ``(r, phi, z)`` to ``N`` values of the flux
            label ``s`` that thermal profiles are parametrized by.  Required
            for collisional tracing; the values are appended as an extra
            interpolant column.  The callable must return finite values on
            the whole grid box, including outside the last closed flux
            surface.
        dtype: The dtype of the returned table.
        rrange, phirange, zrange: For a DESC field, and only for one, the grid
            to tabulate it on, each ``(start, end, n_cells)`` as simsopt's
            InterpolatedField takes them. phirange must be
            ``(0, 2 pi / nfp, n_cells)``.
        source_grid: For a DESC field, and only for one, the source grid
            passed to its ``compute_magnetic_field``, e.g. the quadrature of
            a coil set; None uses DESC's default.
        chunk_size: For a DESC field, and only for one, how many grid points
            are differentiated at once, which bounds the memory the evaluation
            of B and of its derivatives takes; None means 1000.
        vacuum: If False, also tabulate :math:`\nabla \times B`
            (:math:`= \mu_0 J`), which the full guiding-center equations
            need. Only a DESC field provides it.

    Returns:
        r_range : (r_start, r_end, number of grid points in r)
        phi_range : (phi_start, phi_end, number of grid points in phi)
        z_range : (z_start, z_end, number of grid points in z)
        cell_quad_pts : Interpolant data reordered for GPU access. Shape is
            ``(n_cells * 64, n_features)`` where columns contain the magnetic
            field, gradient of |B|, the signed distance function, curl B when
            ``vacuum`` is False, and, when ``flux_label`` is given, the flux
            label values at the spline quadrature nodes for each cell.

    Raises:
        ValueError: If a DESC field is given without rrange, phirange and
            zrange, or with a malformed one; if any of the DESC-only
            arguments is given with a simsopt field; or if vacuum is False
            for a field that is not a DESC field.
    """
    is_desc = _is_desc_field(field)
    if is_desc:
        grid = _desc_grid(rrange, phirange, zrange)
    else:
        desc_only = {
            "rrange": rrange,
            "phirange": phirange,
            "zrange": zrange,
            "source_grid": source_grid,
            "chunk_size": chunk_size,
        }
        given = [name for name, value in desc_only.items() if value is not None]
        if given:
            raise ValueError(
                f"{', '.join(given)} only apply to a DESC field; a simsopt "
                "InterpolatedField is tabulated on its own grid"
            )
        if not vacuum:
            raise ValueError(
                "vacuum=False needs curl B, which is only computed for a DESC field"
            )
        grid = (field.r_range, field.phi_range, field.z_range)
    r_range, phi_range, z_range = ((a, b, 3 * n + 1) for a, b, n in grid)

    r_grid = np.linspace(r_range[0], r_range[1], r_range[2])
    phi_grid = np.linspace(phi_range[0], phi_range[1], phi_range[2])
    z_grid = np.linspace(z_range[0], z_range[1], z_range[2])

    quad_pts = np.empty((r_range[2] * phi_range[2] * z_range[2], 3))
    for i in range(r_range[2]):
        for j in range(phi_range[2]):
            for k in range(z_range[2]):
                quad_pts[phi_range[2] * z_range[2] * i + z_range[2] * j + k, :] = [
                    r_grid[i],
                    phi_grid[j],
                    z_grid[k],
                ]

    # Quantities to interpolate
    if is_desc:
        B, jac = _desc_B_and_jacobian(field, quad_pts, source_grid, chunk_size)
        GradAbsB = _GradAbsB_from_jacobian(B, jac, quad_pts[:, 0])
    else:
        field.set_points_cyl(quad_pts)
        B = field.B_cyl()
        GradAbsB = field.GradAbsB_cyl()

    signed_dist_vals = surface_classifier.evaluate_rphiz(quad_pts)

    columns = [B, GradAbsB, signed_dist_vals]
    if not vacuum:
        columns.append(_curlB_from_jacobian(B, jac, quad_pts[:, 0]))
    if flux_label is not None:
        s_vals = np.asarray(flux_label(quad_pts), dtype=float).reshape(-1)
        if s_vals.shape[0] != quad_pts.shape[0]:
            raise ValueError(
                f"flux_label returned {s_vals.shape[0]} values for "
                f"{quad_pts.shape[0]} grid points"
            )
        if not np.all(np.isfinite(s_vals)):
            raise ValueError(
                "flux_label returned non-finite values on the interpolation "
                "grid; extend it smoothly beyond the last closed flux surface "
                "(values above 1 are clamped by the profile lookup)"
            )
        columns.append(s_vals[:, None])
    quad_info = np.hstack(columns)

    # reorder for device memory accesses
    r_ncells = int((r_range[2] - 1) / 3)
    phi_ncells = int((phi_range[2] - 1) / 3)
    z_ncells = int((z_range[2] - 1) / 3)
    n_windows = r_ncells * phi_ncells * z_ncells

    cell_quad_pts = np.empty((n_windows, quad_info.shape[1], 64))
    for cell_r in range(r_ncells):
        for cell_phi in range(phi_ncells):
            for cell_z in range(z_ncells):
                window_id = (
                    cell_r * phi_ncells * z_ncells + cell_phi * z_ncells + cell_z
                )

                # iterate over spline locations for this cell
                window = np.empty((64, quad_info.shape[1]))
                for i in range(4):
                    for j in range(4):
                        for k in range(4):
                            row_idx = 16 * i + 4 * j + k
                            window[row_idx, :] = quad_info[
                                phi_range[2] * z_range[2] * (3 * cell_r + i)
                                + z_range[2] * (3 * cell_phi + j)
                                + 3 * cell_z
                                + k,
                                :,
                            ]

                # tranpose each window independently
                cell_quad_pts[window_id, :, :] = window.T

    cell_quad_pts = np.ascontiguousarray(cell_quad_pts)

    return r_range, phi_range, z_range, cell_quad_pts.astype(dtype)
