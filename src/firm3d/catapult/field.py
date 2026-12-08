__all__ = [
    "CatapultBoozerField",
    "CatapultPerturbedBoozerField",
    "CatapultCartesianField",
]

import warnings

import numpy as np

from firm3d.catapult.utils import (
    boozer_interpolant,
    boozer_saw_interpolant,
    cartesian_interpolant,
)
from firm3d.field.boozermagneticfield import (
    ShearAlfvenWave,
    ShearAlfvenWavesSuperposition,
)

_PRECISIONS = {"double": np.float64, "single": np.float32}


def _dtype_from_precision(precision):
    """
    Map a precision name, "double" or "single", or a numpy float dtype, onto
    np.float64 or np.float32.
    """
    if isinstance(precision, str) and precision.lower() in _PRECISIONS:
        return np.dtype(_PRECISIONS[precision.lower()])
    dtype = np.dtype(precision)
    if dtype not in (np.float32, np.float64):
        raise ValueError(f"precision must be 'double' or 'single', got {precision!r}")
    return dtype


class _CatapultBoozerTable:
    """What the Boozer field objects share: the precision and the equilibrium."""

    def __init__(self, B0, ns, ntheta, nzeta, precision, field_types):
        self.dtype = _dtype_from_precision(precision)
        self.ns, self.ntheta, self.nzeta = ns, ntheta, nzeta
        if B0.field_type not in field_types:
            raise ValueError(
                f"Unsupported field type {B0.field_type!r}, expected one of "
                f"{field_types}"
            )
        self.field_type = B0.field_type
        self.vacuum = B0.field_type == "vac"
        self.nfp = B0.nfp
        self.psi0 = B0.psi0

    @property
    def precision(self):
        return "single" if self.dtype == np.float32 else "double"


class CatapultBoozerField(_CatapultBoozerTable):
    r"""
    An equilibrium magnetic field in Boozer coordinates tabulated for CATAPULT.

    The GPU kernels read the field from a table of :math:`|B|`, its
    derivatives, :math:`G`, :math:`I` and :math:`\iota` on a grid in
    :math:`(s, \theta, \zeta)`. This class builds that table once, at a chosen
    resolution and precision, so that it can be reused across tracing calls;
    it is the GPU counterpart of :class:`InterpolatedBoozerField`. Pass it as
    the ``field`` argument of :func:`trace_particles_boozer_gpu` or
    :func:`save_trajectories_boozer_gpu`. For a perturbed field use
    :class:`CatapultPerturbedBoozerField`.

    Args:
        field: A :class:`BoozerMagneticField` of type ``"vac"`` or ``""``.
        ns, ntheta, nzeta: The number of interpolation cells in each
            coordinate.
        precision: ``"double"`` (the default) or ``"single"``: the precision
            the table is stored in and the kernels run in. Single precision
            is faster and halves the memory, and reproduces double
            precision loss fractions; it does not reproduce individual
            orbits, which diverge from their double precision counterparts
            by about as much as they do under a tenfold change of the
            solver tolerance. Use it for statistics over an ensemble, not
            for following a particular particle.
        stellsym: Whether to use stellarator symmetry: tabulate only
            :math:`\theta \in [0, \pi]` and map :math:`\theta > \pi` onto
            it. The default, None, takes ``field.stellsym``. With False,
            :math:`\theta` covers :math:`[0, 2\pi]` with ``2 * ntheta``
            cells, at the same resolution, which a field without stellarator
            symmetry needs. True for a non-symmetric field traces a
            symmetrized copy of it, and warns.

    Attributes:
        dtype: The numpy dtype matching ``precision``.
        srange, trange, zrange: ``(start, end, npoints)`` of the grid in each
            coordinate.
        quad_info: The tabulated field, in ``dtype``.
        maxJ: The largest Jacobian seen on the grid, for rejection sampling
            of positions.
        stellsym: Whether the kernels use stellarator symmetry.
        field_type, vacuum, nfp, psi0: Taken from the field.
    """

    def __init__(self, field, ns, ntheta, nzeta, precision="double", stellsym=None):
        if isinstance(field, ShearAlfvenWave):
            raise TypeError(
                "CatapultBoozerField tabulates equilibrium fields; use "
                "CatapultPerturbedBoozerField for a ShearAlfvenWavesSuperposition"
            )
        super().__init__(field, ns, ntheta, nzeta, precision, ("vac", ""))
        self.field = field
        field_stellsym = bool(getattr(field, "stellsym", True))
        if stellsym is None:
            stellsym = field_stellsym
        elif stellsym and not field_stellsym:
            warnings.warn(
                "stellsym=True for a field without stellarator symmetry: theta > pi "
                "is mirrored onto theta < pi, so a symmetrized field is traced",
                RuntimeWarning,
                stacklevel=2,
            )
        self.stellsym = bool(stellsym)
        self.srange, self.trange, self.zrange, self.quad_info, self.maxJ = (
            boozer_interpolant(
                field,
                field.nfp,
                ns,
                ntheta,
                nzeta,
                vacuum=self.vacuum,
                dtype=self.dtype,
                stellsym=self.stellsym,
            )
        )


class CatapultPerturbedBoozerField(_CatapultBoozerTable):
    r"""
    A magnetic field in Boozer coordinates with shear Alfven waves, tabulated
    for CATAPULT.

    Builds the table the perturbed GPU kernels read, once, from the equilibrium
    under the waves, and keeps the waves' harmonics alongside it. Pass it as
    the ``perturbed_field`` argument of
    :func:`trace_particles_boozer_perturbed_gpu`.

    Args:
        perturbed_field: A :class:`ShearAlfvenWavesSuperposition` whose
            equilibrium is of type ``"vac"`` or ``"nok"``.
        ns, ntheta, nzeta: The number of interpolation cells in each
            coordinate.
        precision: ``"double"`` (the default) or ``"single"``: the precision
            the table is stored in and the kernels run in. Single precision
            is faster and halves the memory, and reproduces double
            precision loss fractions; it does not reproduce individual
            orbits, which diverge from their double precision counterparts
            by about as much as they do under a tenfold change of the
            solver tolerance. Use it for statistics over an ensemble, not
            for following a particular particle.

    Attributes:
        dtype: The numpy dtype matching ``precision``.
        srange, trange, zrange: ``(start, end, npoints)`` of the grid in each
            coordinate.
        quad_info: The tabulated equilibrium, in ``dtype``.
        maxJ: The largest Jacobian seen on the grid, for rejection sampling
            of positions.
        field_type, vacuum, nfp, psi0: Taken from the equilibrium.
        stellsym: Always True: the perturbed kernels tabulate only
            :math:`\theta \in [0, \pi]`, so the equilibrium must be
            stellarator symmetric.
        saw_omega, saw_srange, saw_m, saw_n, saw_phihats, saw_nharmonics: The
            waves, as the kernels take them.
    """

    def __init__(self, perturbed_field, ns, ntheta, nzeta, precision="double"):
        if not isinstance(perturbed_field, ShearAlfvenWavesSuperposition):
            raise TypeError(
                "CatapultPerturbedBoozerField needs a ShearAlfvenWavesSuperposition; "
                "use CatapultBoozerField for an equilibrium field"
            )
        B0 = perturbed_field.B0
        if not getattr(B0, "stellsym", True):
            raise ValueError(
                "the perturbed GPU kernels use stellarator symmetry, but the "
                "equilibrium under the waves is not stellarator symmetric"
            )
        super().__init__(B0, ns, ntheta, nzeta, precision, ("vac", "nok"))
        self.stellsym = True
        self.perturbed_field = perturbed_field
        self.B0 = B0
        self.srange, self.trange, self.zrange, self.quad_info, self.maxJ = (
            boozer_saw_interpolant(B0, B0.nfp, ns, ntheta, nzeta, dtype=self.dtype)
        )
        waves = [perturbed_field.get_wave(i) for i in range(len(perturbed_field))]
        self.saw_nharmonics = len(waves)
        self.saw_omega = waves[0].omega
        saw_s = waves[0].phihat.get_s_basis()
        self.saw_srange = (saw_s[0], saw_s[-1], len(saw_s))
        self.saw_m = [wave.Phim for wave in waves]
        self.saw_n = [wave.Phin for wave in waves]
        self.saw_phihats = np.ascontiguousarray(
            np.column_stack(
                [np.array([wave.phihat(s_val) for s_val in saw_s]) for wave in waves]
            ),
            dtype=self.dtype,
        )


class CatapultCartesianField:
    r"""
    A magnetic field in Cartesian coordinates tabulated for CATAPULT.

    Builds the table the Cartesian GPU kernel reads, once, so that it can be
    reused across tracing calls. Pass it as the ``field`` argument of
    :func:`trace_particles_cartesian_gpu` or
    :func:`save_trajectories_cartesian_gpu`, with ``surface_classifier=None``.

    Args:
        field: The magnetic field: a simsopt :class:`InterpolatedField` in
            cylindrical coordinates, tabulated on its own grid (its
            ``r_range``, ``phi_range`` and ``z_range``), or a DESC
            ``_MagneticField`` such as a coil set, tabulated on the grid given
            by ``rrange``, ``phirange`` and ``zrange``, with
            :math:`\nabla |B|` from JAX automatic differentiation.
        surface_classifier: A simsopt :class:`SurfaceClassifier`. Its signed
            distance to the plasma boundary is tabulated alongside the field
            and is what the kernel tests to decide that a particle is lost.
        precision: ``"double"`` (the default) or ``"single"``: the precision
            the table is stored in and the kernel runs in. Single precision
            is faster and halves the memory, and reproduces double
            precision loss fractions; it does not reproduce individual
            orbits, which diverge from their double precision counterparts
            by about as much as they do under a tenfold change of the
            solver tolerance. Use it for statistics over an ensemble, not
            for following a particular particle.
        flux_label: Optional callable mapping an ``(N, 3)`` array of
            cylindrical points ``(r, phi, z)`` to the flux label ``s``. It is
            tabulated as an extra column and is what the collisional kernel
            reads to evaluate the thermal profiles, so
            :func:`trace_particles_cartesian_with_collisions_gpu` requires a
            field built with one, and the collisionless entry points refuse
            one. Collisions are traced in double precision.
        stellsym: Whether to use stellarator symmetry: look up only
            :math:`z \geq 0` and map :math:`z < 0` onto it. The default,
            None, uses it exactly when the grid has no :math:`z < 0` part,
            where it is needed; a grid that covers :math:`z < 0` is then read
            directly, which a field without stellarator symmetry needs.
            False with a grid that starts at :math:`z \geq 0` raises.
        rrange, phirange, zrange: For a DESC field, and only for one, the
            grid to tabulate it on, each ``(start, end, n_cells)`` as simsopt's
            InterpolatedField takes them; phirange must be
            ``(0, 2 pi / nfp, n_cells)``. A zrange starting at 0 tabulates
            only :math:`z \geq 0` and relies on stellarator symmetry.
        source_grid: For a DESC field, the source grid its
            ``compute_magnetic_field`` takes, e.g. the quadrature of a coil
            set; None uses DESC's default.
        chunk_size: For a DESC field, how many grid points are differentiated
            at once, which bounds the memory B and its derivatives take; None
            means 1000.
        vacuum: Whether to trace with the vacuum guiding-center equations,
            which assume :math:`\nabla \times B = 0`. With False, curl B is
            tabulated as well and the full guiding-center equations are
            traced, which keep the terms in the plasma current: the part of
            the curvature drift that :math:`\mu_0 J_\perp` contributes, and
            the correction :math:`\mu_0 J_\parallel` makes to
            :math:`B^*_\parallel`. Only a DESC field provides curl B.

    Attributes:
        dtype: The numpy dtype matching ``precision``.
        rrange, phirange, zrange: ``(start, end, npoints)`` of the table in
            each coordinate, with ``npoints = 3 * n_cells + 1``.
        quad_info: The tabulated field and distance function, in ``dtype``.
        has_flux_label: Whether the flux label column is present.
        stellsym: Whether the kernel uses stellarator symmetry.
        vacuum: Whether the vacuum guiding-center equations are traced.
    """

    def __init__(
        self,
        field,
        surface_classifier,
        precision="double",
        flux_label=None,
        stellsym=None,
        rrange=None,
        phirange=None,
        zrange=None,
        source_grid=None,
        chunk_size=None,
        vacuum=True,
    ):
        self.dtype = _dtype_from_precision(precision)
        if flux_label is not None and self.dtype != np.float64:
            raise ValueError(
                "a flux label is tabulated for collisional tracing, which runs "
                "in double precision; pass precision='double'"
            )
        self.field = field
        self.surface_classifier = surface_classifier
        self.has_flux_label = flux_label is not None
        self.rrange, self.phirange, self.zrange, self.quad_info = cartesian_interpolant(
            field,
            surface_classifier,
            flux_label=flux_label,
            dtype=self.dtype,
            rrange=rrange,
            phirange=phirange,
            zrange=zrange,
            source_grid=source_grid,
            chunk_size=chunk_size,
            vacuum=vacuum,
        )
        self.vacuum = bool(vacuum)
        half_domain = self.zrange[0] >= 0
        if stellsym is None:
            stellsym = half_domain
        elif not stellsym and half_domain:
            raise ValueError(
                "stellsym=False needs a grid that also covers z < 0, but the z "
                f"range starts at {self.zrange[0]}; build the field on a z range "
                "spanning the whole plasma"
            )
        self.stellsym = bool(stellsym)

    @property
    def precision(self):
        return "single" if self.dtype == np.float32 else "double"
