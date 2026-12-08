"""
Analytic magnetic fields in cylindrical coordinates and a torus-shaped loss
surface, with the interface cartesian_interpolant reads from a simsopt
InterpolatedField and SurfaceClassifier, so that Cartesian GPU tracing can be
tested without simsopt; and DESC fields to test the DESC path against.
"""

import importlib.util

import numpy as np

HAS_DESC = importlib.util.find_spec("desc") is not None


class AnalyticCylindricalField:
    r"""
    :math:`B = B_0 R_0 / R \, e_\phi + B_z e_z + B_x e_x`, a vacuum field
    (curl- and divergence-free away from :math:`R = 0`).

    With :math:`B_x = 0` it is stellarator symmetric: :math:`B_R(R, -\phi, -Z)
    = -B_R(R, \phi, Z)`, while :math:`B_\phi` and :math:`B_Z` are even. A
    uniform horizontal field :math:`B_x` breaks that symmetry.

    ``r_range``, ``phi_range`` and ``z_range`` are ``(start, end, n_cells)``,
    as on a simsopt InterpolatedField; ``phi_range`` must cover a whole field
    period, which is :math:`2\pi` once :math:`B_x \neq 0`.
    """

    def __init__(self, B0, R0, Bz, Bx, r_range, phi_range, z_range):
        self.B0, self.R0, self.Bz, self.Bx = B0, R0, Bz, Bx
        self.r_range, self.phi_range, self.z_range = r_range, phi_range, z_range
        self._rphiz = np.zeros((0, 3))

    def set_points_cyl(self, rphiz):
        self._rphiz = np.asarray(rphiz, dtype=float).reshape(-1, 3)

    def B_cyl(self):
        R, phi = self._rphiz[:, 0], self._rphiz[:, 1]
        return np.column_stack(
            (
                self.Bx * np.cos(phi),
                self.B0 * self.R0 / R - self.Bx * np.sin(phi),
                np.full_like(R, self.Bz),
            )
        )

    def GradAbsB_cyl(self):
        """(d|B|/dR, (1/R) d|B|/dphi, d|B|/dZ)."""
        R, phi = self._rphiz[:, 0], self._rphiz[:, 1]
        B = self.B_cyl()
        AbsB = np.linalg.norm(B, axis=1)
        dBphi_dR = -self.B0 * self.R0 / R**2
        dBR_dphi = -self.Bx * np.sin(phi)
        dBphi_dphi = -self.Bx * np.cos(phi)
        return np.column_stack(
            (
                B[:, 1] * dBphi_dR / AbsB,
                (B[:, 0] * dBR_dphi + B[:, 1] * dBphi_dphi) / (R * AbsB),
                np.zeros_like(R),
            )
        )


class TorusClassifier:
    """
    Signed distance to a circular torus of major radius R0 and minor radius a,
    positive inside, as SurfaceClassifier.evaluate_rphiz returns it.
    """

    def __init__(self, R0, a):
        self.R0, self.a = R0, a

    def evaluate_rphiz(self, rphiz):
        rphiz = np.asarray(rphiz, dtype=float).reshape(-1, 3)
        return (self.a - np.hypot(rphiz[:, 0] - self.R0, rphiz[:, 2]))[:, None]


def torus_field(Bx=0.0, n_cells=16, full_z=True, R0=5.0, a=1.0):
    """
    An AnalyticCylindricalField (B0 = 5 T, Bz = 0.25 T) on a grid around a torus
    of major radius R0 and minor radius a, and that torus as the loss surface.
    The grid covers z in [-1.5 a, 1.5 a], or only z >= 0 when full_z is False,
    and one toroidal turn.
    """
    zmin = -1.5 * a if full_z else 0.0
    field = AnalyticCylindricalField(
        B0=5.0,
        R0=R0,
        Bz=0.25,
        Bx=Bx,
        r_range=(R0 - 1.5 * a, R0 + 1.5 * a, n_cells),
        phi_range=(0.0, 2 * np.pi, 4 * n_cells),
        z_range=(zmin, 1.5 * a, n_cells if full_z else n_cells // 2),
    )
    return field, TorusClassifier(R0, a)


def sample_inside(n, R0=5.0, a=1.0, fill=0.6, seed=0):
    """n points (R, phi, Z) inside the torus, within fill * a of its axis."""
    rng = np.random.default_rng(seed)
    r = fill * a * np.sqrt(rng.uniform(size=n))
    theta = rng.uniform(0, 2 * np.pi, size=n)
    phi = rng.uniform(0, 2 * np.pi, size=n)
    return np.column_stack((R0 + r * np.cos(theta), phi, r * np.sin(theta)))


def rphiz_to_xyz(rphiz):
    return np.column_stack(
        (
            rphiz[:, 0] * np.cos(rphiz[:, 1]),
            rphiz[:, 0] * np.sin(rphiz[:, 1]),
            rphiz[:, 2],
        )
    )


def desc_analytic_field(field):
    """
    The AnalyticCylindricalField field as a DESC field: a 1/R toroidal field
    and a uniform vertical one, plus the uniform horizontal field B_x as the
    gradient of the scalar potential B_x R cos(phi).
    """
    import jax.numpy as jnp
    from desc.magnetic_fields import (
        ScalarPotentialField,
        ToroidalMagneticField,
        VerticalMagneticField,
    )

    def potential(R, phi, Z, Bx):
        return Bx * R * jnp.cos(phi)

    return (
        ToroidalMagneticField(field.B0, field.R0)
        + VerticalMagneticField(field.Bz)
        + ScalarPotentialField(potential, {"Bx": field.Bx})
    )


def desc_ripple_coils(n_coils=8, R0=5.0, radius=1.6, current=2e7):
    """
    n_coils circular DESC coils of the given radius around the torus of
    torus_field, about 6 T on its axis, whose field has a toroidal ripple of
    period 2 pi / n_coils: a three-dimensional field computed by Biot-Savart.
    """
    from desc.coils import CoilSet, FourierPlanarCoil

    coil = FourierPlanarCoil(
        current=current, center=[R0, 0, 0], normal=[0, 1, 0], r_n=radius
    )
    return CoilSet.linspaced_angular(coil, n=n_coils)


class Tokamak:
    r"""
    An axisymmetric, divergence-free field with a plasma current, with flux
    function :math:`\psi = (k R_0 / 2) ((R - R_0)^2 + Z^2)`,
    :math:`k = B_0 \iota / R_0`, and poloidal current function
    :math:`F = B_0 R_0 + \beta \psi`:

    .. math::
        B = F(\psi) / R \, e_\phi + \nabla \psi \times \nabla \phi,
        \qquad
        \nabla \times B = \beta B_{pol} - (k R_0 / R) (1 + R_0 / R) \, e_\phi.

    The guiding-center equations with curl B conserve the canonical toroidal
    momentum :math:`P_\phi = q \psi + m v_\parallel R B_\phi / |B|` exactly.
    With :math:`\beta = 0` the current is toroidal, and its curl B only moves
    the guiding center toroidally and rescales time, so the vacuum equations,
    which drop curl B, conserve :math:`P_\phi` as well; with
    :math:`\beta \neq 0`, :math:`\nabla \times B \cdot \nabla |B| \neq 0`
    and they do not.
    """

    def __init__(self, B0=5.0, R0=5.0, iota=1.0, beta=0.0):
        self.B0, self.R0, self.k, self.beta = B0, R0, B0 * iota / R0, beta

    def B(self, rphiz):
        R, Z = rphiz[:, 0], rphiz[:, 2]
        k, R0 = self.k, self.R0
        F = self.B0 * R0 + self.beta * self.psi(rphiz)
        return np.column_stack((-k * R0 * Z / R, F / R, k * R0 * (R - R0) / R))

    def curl_B(self, rphiz):
        R = rphiz[:, 0]
        k, R0 = self.k, self.R0
        B = self.B(rphiz)
        return np.column_stack(
            (self.beta * B[:, 0], -(k * R0 / R) * (1 + R0 / R), self.beta * B[:, 2])
        )

    def psi(self, rphiz):
        R, Z = rphiz[:, 0], rphiz[:, 2]
        return 0.5 * self.k * self.R0 * ((R - self.R0) ** 2 + Z**2)

    def P_phi(self, rphiz, vpar, charge_over_mass):
        """Canonical toroidal momentum per unit mass."""
        B = self.B(rphiz)
        b_phi = B[:, 1] / np.linalg.norm(B, axis=1)
        return charge_over_mass * self.psi(rphiz) + vpar * rphiz[:, 0] * b_phi

    def desc(self):
        """The same field as a DESC magnetic field."""
        import jax.numpy as jnp
        from desc.magnetic_fields import _MagneticField

        B0, R0, k, beta = self.B0, self.R0, self.k, self.beta

        class TokamakField(_MagneticField):
            def __init__(self):
                pass

            def compute_magnetic_field(
                self,
                coords,
                params=None,
                basis="rpz",
                source_grid=None,
                transforms=None,
                chunk_size=None,
            ):
                assert basis == "rpz"
                coords = jnp.atleast_2d(jnp.asarray(coords))
                R, Z = coords[:, 0], coords[:, 2]
                F = B0 * R0 + beta * 0.5 * k * R0 * ((R - R0) ** 2 + Z**2)
                return jnp.stack(
                    (-k * R0 * Z / R, F / R, k * R0 * (R - R0) / R), axis=1
                )

            def compute_magnetic_vector_potential(self, *args, **kwargs):
                raise NotImplementedError

        return TokamakField()


def desc_vacuum_field(Bx=0.2, Bxz=0.05):
    r"""
    A three-dimensional vacuum DESC field, curl-free up to round-off: the
    field of torus_field with a horizontal field B_x, plus the gradient of the
    harmonic potential :math:`B_{xz} x z = B_{xz} R Z \cos\phi`. Every term
    of the curl in cylindrical components is nonzero in it, and each one is
    needed for them to cancel.
    """
    import jax.numpy as jnp
    from desc.magnetic_fields import ScalarPotentialField

    def potential(R, phi, Z, Bxz):
        return Bxz * R * Z * jnp.cos(phi)

    analytic, _ = torus_field(Bx=Bx)
    return desc_analytic_field(analytic) + ScalarPotentialField(potential, {"Bxz": Bxz})


def rphiz_of(xyz):
    return np.column_stack(
        (np.hypot(xyz[:, 0], xyz[:, 1]), np.arctan2(xyz[:, 1], xyz[:, 0]), xyz[:, 2])
    )
