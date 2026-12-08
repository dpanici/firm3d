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
