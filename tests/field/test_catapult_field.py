import unittest
from pathlib import Path

import numpy as np

from firm3d.catapult.field import (
    CatapultBoozerField,
    CatapultCartesianField,
    CatapultPerturbedBoozerField,
)
from firm3d.catapult.tracing import (
    save_trajectories_boozer_gpu,
    trace_particles_boozer_gpu,
    trace_particles_boozer_perturbed_gpu,
)
from firm3d.catapult.utils import (
    _curlB_from_jacobian,
    _desc_B_and_GradAbsB,
    _desc_B_and_jacobian,
    boozer_interpolant,
    boozer_saw_interpolant,
    cartesian_interpolant,
)
from firm3d.field.boozermagneticfield import (
    BoozerRadialInterpolant,
    ShearAlfvenWavesSuperposition,
)
from firm3d.field.tracing import trace_particles_boozer
from firm3d.saw.ae3d import AE3DEigenvector

from .cylindrical_test_fields import (
    HAS_DESC,
    Tokamak,
    desc_analytic_field,
    desc_ripple_coils,
    desc_vacuum_field,
    sample_inside,
    torus_field,
)

TEST_DIR = (Path(__file__).parent / ".." / "test_files").resolve()
EXAMPLES_DIR = (Path(__file__).parent / ".." / ".." / "examples").resolve()
filename_vac = str(TEST_DIR / "boozmn_LandremanPaul2021_QA_lowres.nc")
filename_mhd = str(TEST_DIR / "boozmn_n3are_R7.75B5.7.nc")
# not stellarator symmetric
filename_lasym = str(TEST_DIR / "boozmn_LandremanSenguptaPlunk_section5p3.nc")
filename_ae = str(EXAMPLES_DIR / "tracing_with_AE" / "ae.npy")

RESOLUTION = (2, 3, 4)


def get_saw(field):
    return ShearAlfvenWavesSuperposition.from_ae3d(
        eigenvector=AE3DEigenvector.load_from_numpy(filename=filename_ae),
        B0=field,
        max_dB_normal_by_B0=5e-3,
        minor_radius_meters=1.7,
    )


class TestCatapultBoozerField(unittest.TestCase):
    """
    Building the field objects needs no GPU, so these run in the CPU suite.
    """

    def setUp(self):
        self.field = BoozerRadialInterpolant(filename_vac, 3, enforce_vacuum=True)

    def test_matches_interpolant(self):
        cfield = CatapultBoozerField(self.field, *RESOLUTION)
        srange, trange, zrange, quad_info, maxJ = boozer_interpolant(
            self.field, self.field.nfp, *RESOLUTION, vacuum=True
        )
        self.assertEqual(cfield.srange, srange)
        self.assertEqual(cfield.trange, trange)
        self.assertEqual(cfield.zrange, zrange)
        np.testing.assert_array_equal(cfield.quad_info, quad_info)
        self.assertEqual(cfield.maxJ, maxJ)
        self.assertEqual(cfield.dtype, np.float64)
        self.assertEqual(cfield.precision, "double")
        self.assertTrue(cfield.vacuum)
        self.assertEqual(cfield.field_type, "vac")
        self.assertEqual(cfield.nfp, self.field.nfp)
        self.assertEqual(cfield.psi0, self.field.psi0)

    def test_single_precision(self):
        double = CatapultBoozerField(self.field, *RESOLUTION)
        single = CatapultBoozerField(self.field, *RESOLUTION, precision="single")
        self.assertEqual(single.dtype, np.float32)
        self.assertEqual(single.precision, "single")
        np.testing.assert_array_equal(
            single.quad_info, double.quad_info.astype(np.float32)
        )
        self.assertEqual(
            CatapultBoozerField(self.field, *RESOLUTION, precision=np.float32).dtype,
            np.float32,
        )

    def test_finite_beta(self):
        field = BoozerRadialInterpolant(filename_mhd, 3)
        cfield = CatapultBoozerField(field, *RESOLUTION)
        self.assertFalse(cfield.vacuum)
        self.assertEqual(cfield.field_type, "")

    def test_stellsym(self):
        ns, ntheta, nzeta = RESOLUTION
        # a symmetric field tabulates theta in [0, pi] by default
        half = CatapultBoozerField(self.field, *RESOLUTION)
        self.assertTrue(half.stellsym)
        self.assertEqual(half.trange, (0, np.pi, 3 * ntheta + 1))
        # and [0, 2 pi] without symmetry, with twice the cells, whose first
        # half are those of the symmetric table
        full = CatapultBoozerField(self.field, *RESOLUTION, stellsym=False)
        self.assertFalse(full.stellsym)
        self.assertEqual(full.trange, (0, 2 * np.pi, 3 * 2 * ntheta + 1))
        ncols = half.quad_info.shape[1]
        np.testing.assert_allclose(
            full.quad_info.reshape(ns, 2 * ntheta, nzeta, ncols, 64)[:, :ntheta],
            half.quad_info.reshape(ns, ntheta, nzeta, ncols, 64),
            rtol=1e-12,
            atol=1e-12,
        )

        # a field without stellarator symmetry is tabulated over [0, 2 pi]
        lasym = BoozerRadialInterpolant(
            filename_lasym, 3, mpol=20, ntor=18, enforce_vacuum=True
        )
        self.assertFalse(lasym.stellsym)
        cfield = CatapultBoozerField(lasym, *RESOLUTION)
        self.assertFalse(cfield.stellsym)
        self.assertEqual(cfield.trange, (0, 2 * np.pi, 3 * 2 * ntheta + 1))
        # and forcing symmetry on it, which traces a symmetrized field, warns
        with self.assertWarns(RuntimeWarning):
            forced = CatapultBoozerField(lasym, *RESOLUTION, stellsym=True)
        self.assertTrue(forced.stellsym)
        self.assertEqual(forced.trange, (0, np.pi, 3 * ntheta + 1))

    def test_rejects(self):
        with self.assertRaises(ValueError):
            CatapultBoozerField(self.field, *RESOLUTION, precision="half")
        # a perturbed field belongs to CatapultPerturbedBoozerField
        with self.assertRaises(TypeError):
            CatapultBoozerField(get_saw(self.field), *RESOLUTION)
        cfield = CatapultBoozerField(self.field, *RESOLUTION)
        stz = np.array([[0.5, 0.0, 0.0]])
        vpar = np.array([1e6])
        # the tracers take a tabulated field, not the field it was built from
        with self.assertRaises(TypeError):
            trace_particles_boozer_gpu(self.field, stz, vpar)
        # CATAPULT takes one kinetic energy for all particles
        with self.assertRaises(ValueError):
            trace_particles_boozer_gpu(cfield, stz, vpar, Ekin=np.array([1e6]))


class TestCatapultPerturbedBoozerField(unittest.TestCase):
    def setUp(self):
        self.field = BoozerRadialInterpolant(filename_vac, 3, enforce_vacuum=True)
        self.saw = get_saw(self.field)

    def test_matches_interpolant(self):
        cfield = CatapultPerturbedBoozerField(self.saw, *RESOLUTION)
        srange, trange, zrange, quad_info, maxJ = boozer_saw_interpolant(
            self.field, self.field.nfp, *RESOLUTION
        )
        self.assertEqual(
            (cfield.srange, cfield.trange, cfield.zrange), (srange, trange, zrange)
        )
        np.testing.assert_array_equal(cfield.quad_info, quad_info)
        self.assertEqual(cfield.maxJ, maxJ)
        self.assertIs(cfield.B0, self.field)
        self.assertTrue(cfield.vacuum)
        self.assertEqual(cfield.psi0, self.field.psi0)
        self.assertEqual(cfield.saw_nharmonics, len(self.saw))
        self.assertEqual(cfield.saw_phihats.shape[1], len(self.saw))
        self.assertEqual(cfield.saw_omega, self.saw.get_wave(0).omega)

    def test_rejects(self):
        # an equilibrium belongs to CatapultBoozerField
        with self.assertRaises(TypeError):
            CatapultPerturbedBoozerField(self.field, *RESOLUTION)
        self.assertTrue(CatapultPerturbedBoozerField(self.saw, *RESOLUTION).stellsym)

    def test_rejects_asymmetric_equilibrium(self):
        # the perturbed kernels only read theta <= pi
        field = BoozerRadialInterpolant(filename_vac, 3, enforce_vacuum=True)
        field.stellsym = False
        with self.assertRaises(ValueError):
            CatapultPerturbedBoozerField(get_saw(field), *RESOLUTION)

    def test_single_precision(self):
        double = CatapultPerturbedBoozerField(self.saw, *RESOLUTION)
        single = CatapultPerturbedBoozerField(self.saw, *RESOLUTION, precision="single")
        self.assertEqual(single.dtype, np.float32)
        self.assertEqual(single.saw_phihats.dtype, np.float32)
        np.testing.assert_array_equal(
            single.quad_info, double.quad_info.astype(np.float32)
        )
        np.testing.assert_array_equal(
            single.saw_phihats, double.saw_phihats.astype(np.float32)
        )

    def test_refused_before_launch(self):
        # what the kernels cannot take is refused in Python, before any launch
        equilibrium = CatapultBoozerField(self.field, *RESOLUTION)
        perturbed = CatapultPerturbedBoozerField(self.saw, *RESOLUTION)
        stz = np.array([[0.5, 0.0, 0.0], [0.4, 1.0, 2.0]])
        vpar = np.array([1e6, -1e6])
        mus = np.array([1e6, 1e6])

        # each tracer and saver keeps to its kind of field, on both backends
        with self.assertRaises(TypeError):
            trace_particles_boozer_gpu(perturbed, stz, vpar)
        with self.assertRaises(TypeError):
            save_trajectories_boozer_gpu(
                perturbed, stz, vpar, 1e-6, 1e-7, 1.0, 1.0, 1e6, 1e-8
            )
        with self.assertRaises(TypeError):
            trace_particles_boozer_perturbed_gpu(equilibrium, stz, vpar, mus)
        with self.assertRaises(TypeError):
            trace_particles_boozer(self.saw, stz, vpar)

        # a per-particle array of the wrong length would be read past its
        # end by the kernel: one case per path that checks it
        with self.assertRaises(ValueError):
            trace_particles_boozer_gpu(
                equilibrium, stz, vpar[:1], forget_exact_path=True
            )
        with self.assertRaises(ValueError):
            trace_particles_boozer_gpu(
                equilibrium, stz[:, :2], vpar, forget_exact_path=True
            )
        with self.assertRaises(ValueError):
            trace_particles_boozer_gpu(
                equilibrium, stz, vpar, tmax=np.ones(1), forget_exact_path=True
            )
        with self.assertRaises(ValueError):
            trace_particles_boozer_perturbed_gpu(perturbed, stz, vpar, mus[:1])

        # and anything non-finite, which would crash the kernel: one case per
        # check (a per-particle array, the positions, the speed)
        with self.assertRaises(ValueError):
            trace_particles_boozer_gpu(
                equilibrium, stz, np.array([1e6, np.nan]), forget_exact_path=True
            )
        with self.assertRaises(ValueError):
            trace_particles_boozer_gpu(
                equilibrium, stz * np.nan, vpar, forget_exact_path=True
            )
        with self.assertRaises(ValueError):
            trace_particles_boozer_gpu(
                equilibrium, stz, vpar, Ekin=np.nan, forget_exact_path=True
            )

        # trajectories need one tmax for all particles, and cannot yet be
        # saved in a perturbed field
        with self.assertRaises(NotImplementedError):
            trace_particles_boozer_gpu(
                equilibrium, stz, vpar, tmax=np.array([1e-6, 2e-6])
            )
        with self.assertRaises(NotImplementedError):
            trace_particles_boozer_perturbed_gpu(
                perturbed, stz, vpar, mus, forget_exact_path=False
            )


class TestCatapultCartesianField(unittest.TestCase):
    def test_stellsym(self):
        # a grid over z >= 0 only can only be read with symmetry, which is
        # then the default, and refuses to be read without it
        half, surface = torus_field(n_cells=4, full_z=False)
        self.assertTrue(CatapultCartesianField(half, surface).stellsym)
        with self.assertRaises(ValueError):
            CatapultCartesianField(half, surface, stellsym=False)

        # a grid that covers z < 0 is read directly by default, which a field
        # without stellarator symmetry needs, unless symmetry is asked for
        full, surface = torus_field(Bx=0.1, n_cells=4)
        self.assertFalse(CatapultCartesianField(full, surface).stellsym)
        self.assertTrue(CatapultCartesianField(full, surface, stellsym=True).stellsym)

    def test_desc_only_arguments_are_refused_for_other_fields(self):
        # a simsopt-style field is tabulated on its own grid; a second grid,
        # or DESC's evaluation options, would be silently ignored
        field, surface = torus_field(n_cells=4)
        for kw in (
            {"rrange": (4.0, 6.0, 4)},
            {"source_grid": object()},
            {"chunk_size": 10},
        ):
            label = {k: str(v) for k, v in kw.items()}
            refused = self.assertRaisesRegex(ValueError, "only apply to a DESC")
            with self.subTest(**label), refused:
                CatapultCartesianField(field, surface, **kw)

    def test_full_equations_need_a_desc_field(self):
        # curl B is only computed for a DESC field
        field, surface = torus_field(n_cells=4)
        with self.assertRaisesRegex(ValueError, "vacuum=False"):
            CatapultCartesianField(field, surface, vacuum=False)
        self.assertTrue(CatapultCartesianField(field, surface).vacuum)


@unittest.skipUnless(HAS_DESC, "DESC not available")
class TestCartesianInterpolantDESC(unittest.TestCase):
    """
    A DESC field is tabulated from its own compute_magnetic_field, with the
    gradient of |B| from JAX, on a grid the caller gives.
    """

    def test_table_matches_the_analytic_field(self):
        # the analytic field and the same field built from DESC components,
        # on the same grid: the tables must agree to round-off. B_x makes |B|
        # depend on phi, so the phi component of grad|B| is exercised, and
        # with it the 1/R that jax.grad's d/dphi needs to be physical.
        analytic, surface = torus_field(Bx=0.2, n_cells=4)
        grid = {
            "rrange": analytic.r_range,
            "phirange": analytic.phi_range,
            "zrange": analytic.z_range,
        }
        expected = cartesian_interpolant(analytic, surface)
        table = cartesian_interpolant(desc_analytic_field(analytic), surface, **grid)
        for got, want in zip(table[:3], expected[:3]):
            self.assertEqual(tuple(got), tuple(want))
        B_scale = np.max(np.abs(expected[3][:, 0:3]))
        np.testing.assert_allclose(
            table[3], expected[3], rtol=1e-12, atol=1e-12 * B_scale
        )

        # the check above can only catch a missing 1/R if the phi component
        # is not negligible next to the error that would leave
        rphiz = sample_inside(200)
        analytic.set_points_cyl(rphiz)
        dphi = analytic.GradAbsB_cyl()[:, 1]
        self.assertGreater(np.max(np.abs(dphi)), 1e-2)

    def test_gradient_matches_finite_differences(self):
        # the gradient of the field of a set of coils, by Biot-Savart, against
        # central differences of DESC's |B|, in physical components
        coils = desc_ripple_coils()
        rphiz = sample_inside(64, fill=0.9, seed=3)
        B, GradAbsB = _desc_B_and_GradAbsB(coils, rphiz, chunk_size=16)
        np.testing.assert_allclose(
            B, coils.compute_magnetic_field(rphiz, basis="rpz"), rtol=1e-12
        )

        def AbsB(points):
            B = coils.compute_magnetic_field(points, basis="rpz")
            return np.linalg.norm(B, axis=1)

        h = 1e-5  # m
        R = rphiz[:, 0]
        fd = np.empty_like(GradAbsB)
        for i, step in enumerate((h, h / R, h)):
            dx = np.zeros_like(rphiz)
            dx[:, i] = step
            fd[:, i] = (AbsB(rphiz + dx) - AbsB(rphiz - dx)) / (2 * h)
        scale = np.max(np.abs(GradAbsB))
        np.testing.assert_allclose(GradAbsB, fd, rtol=0, atol=1e-6 * scale)
        # the ripple makes the phi component substantial
        self.assertGreater(np.max(np.abs(GradAbsB[:, 1])), 1e-2 * scale)

    def test_catapult_field(self):
        coils = desc_ripple_coils()
        _, surface = torus_field()
        grid = {"rrange": (3.5, 6.5, 2), "phirange": (0, 2 * np.pi / 8, 2)}
        full = CatapultCartesianField(coils, surface, zrange=(-1.5, 1.5, 2), **grid)
        self.assertFalse(full.stellsym)
        self.assertEqual(tuple(full.rrange), (3.5, 6.5, 7))
        self.assertEqual(full.quad_info.shape, (2 * 2 * 2, 7, 64))
        half = CatapultCartesianField(coils, surface, zrange=(0, 1.5, 2), **grid)
        self.assertTrue(half.stellsym)

    def test_source_grid_is_passed_on(self):
        # the first cell of the table holds B at r, phi and z grid points 0 to
        # 3, row 16 i + 4 j + k, as DESC evaluates it on the source grid given
        coils = desc_ripple_coils()
        _, surface = torus_field()
        ranges = ((3.5, 6.5, 2), (0, 2 * np.pi / 8, 2), (-1.5, 1.5, 2))
        r, phi, z = (np.linspace(a, b, 3 * n + 1)[:4] for a, b, n in ranges)
        nodes = np.array([(a, b, c) for a in r for b in phi for c in z])
        grid = dict(zip(("rrange", "phirange", "zrange"), ranges))
        B = {}
        for source_grid in (None, 256):
            table = CatapultCartesianField(
                coils, surface, source_grid=source_grid, **grid
            )
            B[source_grid] = coils.compute_magnetic_field(
                nodes, basis="rpz", source_grid=source_grid
            )
            np.testing.assert_allclose(
                table.quad_info[0, :3, :].T, B[source_grid], rtol=1e-10, atol=1e-10
            )
        # the two source grids give different fields, so the check above
        # tells them apart
        self.assertGreater(np.max(np.abs(B[None] - B[256])), 1e-6)

    def test_grid_is_checked(self):
        coils = desc_ripple_coils()
        _, surface = torus_field()
        good = {
            "rrange": (3.5, 6.5, 2),
            "phirange": (0, 2 * np.pi / 8, 2),
            "zrange": (-1.5, 1.5, 2),
        }
        with self.assertRaisesRegex(ValueError, "rrange, phirange, zrange"):
            CatapultCartesianField(coils, surface)
        with self.assertRaisesRegex(ValueError, "pass zrange"):
            CatapultCartesianField(coils, surface, **dict(good, zrange=None))
        for name, bad in (
            ("rrange", (6.5, 3.5, 2)),
            ("rrange", (3.5, 6.5, 0)),
            ("rrange", (3.5, 6.5, 2.5)),
            ("zrange", (-1.5, 1.5)),
            # the tracer folds phi into [0, phirange[1]), so the table must
            # start at 0 and span a whole number of periods of 2 pi
            ("phirange", (0.1, 2 * np.pi / 8, 2)),
            ("phirange", (0, 2.0, 2)),
        ):
            with self.subTest(**{name: bad}), self.assertRaises(ValueError):
                CatapultCartesianField(coils, surface, **dict(good, **{name: bad}))


@unittest.skipUnless(HAS_DESC, "DESC not available")
class TestCartesianCurlBDESC(unittest.TestCase):
    """curl B of a DESC field, for the full guiding-center equations."""

    def test_curl_B_of_a_current_carrying_field(self):
        # with a poloidal current as well as a toroidal one, all three
        # components of curl B are nonzero
        tokamak = Tokamak(beta=1.0)
        rphiz = sample_inside(200, fill=0.9, seed=6)
        B, jac = _desc_B_and_jacobian(tokamak.desc(), rphiz)
        np.testing.assert_allclose(B, tokamak.B(rphiz), rtol=1e-13, atol=1e-13)
        curl = tokamak.curl_B(rphiz)
        self.assertTrue(np.all(np.max(np.abs(curl), axis=0) > 0.1))
        np.testing.assert_allclose(
            _curlB_from_jacobian(B, jac, rphiz[:, 0]), curl, rtol=0, atol=1e-12
        )

    def test_curl_of_a_vacuum_field_vanishes(self):
        # every term of the curl in cylindrical components is nonzero in this
        # field, and they cancel only if each one is right, the B_phi / R and
        # the 1 / R in front of the phi derivatives included
        rphiz = sample_inside(200, fill=0.9, seed=7)
        B, jac = _desc_B_and_jacobian(desc_vacuum_field(), rphiz)
        R = rphiz[:, 0]
        terms = {
            "dB_Z/dphi / R": jac[:, 2, 1] / R,
            "dB_phi/dZ": jac[:, 1, 2],
            "dB_R/dZ": jac[:, 0, 2],
            "dB_Z/dR": jac[:, 2, 0],
            "dB_phi/dR": jac[:, 1, 0],
            "B_phi / R": B[:, 1] / R,
            "dB_R/dphi / R": jac[:, 0, 1] / R,
        }
        for name, term in terms.items():
            self.assertGreater(np.max(np.abs(term)), 0.01, name)
        np.testing.assert_allclose(_curlB_from_jacobian(B, jac, R), 0, atol=1e-12)

    def test_table_layout(self):
        # curl B follows the boundary distance, and the flux label comes last
        tokamak = Tokamak()
        _, surface = torus_field()
        grid = {
            "rrange": (3.5, 6.5, 2),
            "phirange": (0, 2 * np.pi / 8, 2),
            "zrange": (-1.5, 1.5, 2),
        }
        field = tokamak.desc()
        vacuum = CatapultCartesianField(field, surface, **grid)
        full = CatapultCartesianField(field, surface, vacuum=False, **grid)
        labelled = CatapultCartesianField(
            field,
            surface,
            vacuum=False,
            flux_label=lambda rphiz: tokamak.psi(rphiz),
            **grid,
        )
        self.assertEqual(
            (vacuum.vacuum, full.vacuum, labelled.vacuum), (True, False, False)
        )
        self.assertEqual(vacuum.quad_info.shape[1], 7)
        self.assertEqual(full.quad_info.shape[1], 10)
        self.assertEqual(labelled.quad_info.shape[1], 11)
        np.testing.assert_array_equal(full.quad_info[:, :7], vacuum.quad_info)
        np.testing.assert_array_equal(labelled.quad_info[:, :10], full.quad_info)
        # curl B is toroidal in this field
        np.testing.assert_allclose(full.quad_info[:, [7, 9]], 0, atol=1e-12)
        self.assertLess(np.max(full.quad_info[:, 8]), -0.1)


if __name__ == "__main__":
    unittest.main()
