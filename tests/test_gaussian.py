"""Independent CPU checks of the physical input and raw diagonalization targets."""

import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
from unittest.mock import patch

import numpy as np
from pyscf import df, dft, gto
from scipy.linalg import eigh, null_space


def _molecule(trace):
    meta = trace.metadata
    if (meta["basis"], meta["pseudopotential"], meta["xc"].upper()) != ("gth-tzvp", "gth-pbe", "PBE"):
        raise ValueError("Coefficient export supports GTH-TZVP/GTH-PBE/PBE traces")
    mol = gto.M(
        atom=list(zip(trace.atomic_numbers.tolist(), trace.coordinates_bohr.tolist())),
        unit="Bohr",
        basis=meta["basis"],
        pseudo=meta["pseudopotential"],
        charge=meta["charge"],
        spin=meta["spin"],
        verbose=0,
    )
    if (
        mol.ao_labels() != meta["ao_labels"]
        or list(mol.nelec) != meta["spin_electrons"]
        or not np.allclose(mol.intor_symmetric("int1e_ovlp"), trace.overlap, atol=1e-7, rtol=0)
    ):
        raise ValueError("Rebuilt molecule disagrees with archived AO convention or occupations")
    return mol


class _RawLabelChecks:
    def check_case(self, atoms, mode, charge, spin, density_fit, **settings):
        from scf_traces.archive import load_trace, save_trace
        from scf_traces.gaussian import GaussianProjection, local_gth, make_basis
        from scf_traces.scf import _make_solver, run_scf

        # Exercise a batch boundary without depending on device memory or molecule size.
        init = GaussianProjection._initialize

        def small_batch(projector, *args):
            init(projector, *args)
            projector.batch_size = 2

        with patch.object(GaussianProjection, "_initialize", small_batch):
            original = run_scf(
                atoms,
                mode=mode,
                charge=charge,
                spin=spin,
                density_fit=density_fit,
                save_fock=True,
                **settings,
            )
        with TemporaryDirectory() as directory:
            path = Path(directory) / "generated.npz"
            save_trace(path, original)
            tr = load_trace(path)
        p = tr.gaussian
        self.assertTrue(tr.metadata["converged"])
        np.testing.assert_array_equal(p.gaussian_steps, [s.index for s in tr.steps])
        if settings.get("all_electron"):
            from scf_traces.terminal import molecule

            m = molecule(tr.atomic_numbers, tr.coordinates_bohr, tr.metadata)
        else:
            m = _molecule(tr)
        aux = make_basis(m)
        gram = aux.intor("int1e_ovlp")
        # Compute charges independently from a fine quadrature; check against the analytic fit.
        fine = dft.gen_grid.Grids(m)
        fine.level = 6
        fine.build()
        grid_charge = np.zeros(aux.nao)
        for start in range(0, len(fine.weights), 2048):
            sl = slice(start, start + 2048)
            grid_charge += fine.weights[sl] @ aux.eval_gto("GTOval_sph", fine.coords[sl])
        q = np.zeros(aux.nao)
        for shell in range(aux.nbas):
            if aux.bas_angular(shell) == 0:
                alpha = aux.bas_exp(shell)[0]
                q[aux.ao_loc_nr()[shell]] = (
                    gto.gto_norm(0, alpha) * (np.pi / alpha) ** 1.5 / np.sqrt(4 * np.pi)
                )
        outputs = [p.density_coefficients[i] for i in range(len(tr.steps))] + [p.final_density_coefficients]
        three = df.incore.aux_e2(m, aux, intor="int3c1e", aosym="s1")
        direct = df.incore.aux_e2(m, aux, aosym="s1")
        projection = tr.metadata["gaussian_projection"].get("density_projection", "charge")
        expected = "field_preserving" if settings.get("all_electron") else "charge"
        self.assertEqual(projection, settings.get("density_projection", expected))
        if projection == "field_preserving":
            probes = gto.fakemol_for_charges(m.atom_coords())
            field = gto.intor_cross("int2c2e_ip1", aux, probes, comp=3).transpose(2, 0, 1)
            z = null_space(np.vstack([q, field.reshape(-1, aux.nao)]))
        else:
            z = null_space(q[None, :])
        counts = np.array(m.nelec)
        for i, c in enumerate(outputs):
            if i < len(tr.steps):
                dm = []
                for s, n in enumerate(m.nelec):
                    energies, orbitals = eigh(tr.steps[i].fock_in_ha[s], m.intor("int1e_ovlp"))
                    dm.append(orbitals[:, :n] @ orbitals[:, :n].T)
                    self.assertAlmostEqual(energies[:n].sum(), tr.steps[i].band_energy_ha[s], places=8)
                dm = np.array(dm)
            else:
                dm = tr.final_density.matrices(m.nao)
            target = np.einsum("sij,ijk->sk", dm, three)
            np.testing.assert_allclose(c @ grid_charge, counts, atol=3e-5, rtol=0)
            np.testing.assert_allclose(c @ q, counts, atol=1e-8, rtol=0)
            if projection == "field_preserving":
                for atom in range(m.natm):
                    with m.with_rinv_at_nucleus(atom):
                        ao = 2 * np.einsum("xij,sij->sx", m.intor("int1e_iprinv", comp=3), dm)
                    np.testing.assert_allclose(c @ field[atom].T, ao, atol=1e-8, rtol=0)
            np.testing.assert_allclose((c @ gram - target) @ z, 0, atol=1e-8)
        if mode == "rks":
            for data in (p.vks_moments, p.vks_coefficients, p.vks_gauge_ha, p.density_coefficients):
                np.testing.assert_array_equal(data[:, 0], data[:, 1])
        elif m.nelec[1] == 0:
            np.testing.assert_array_equal(p.density_coefficients[:, 1], 0)
            np.testing.assert_array_equal(p.final_density_coefficients[1], 0)
        else:
            self.assertGreater(np.max(abs(p.vks_moments[:, 0] - p.vks_moments[:, 1])), 1e-4)
            self.assertGreater(np.max(abs(p.density_coefficients[:, 0] - p.density_coefficients[:, 1])), 1e-3)

        # Independent CPU AO and LibXC evaluations on the same physical quadrature.
        device = settings.get("device", "gpu")
        solver = _make_solver(m, mode == "rks", density_fit=density_fit, device=device)
        dm0 = tr.steps[0].density_in.matrices(m.nao)
        dm0 = dm0.sum(axis=0) if mode == "rks" else dm0
        if device == "cpu":
            solver.get_veff(m, dm=dm0)
            x, w = solver.grids.coords, solver.grids.weights
        else:
            import cupy as cp

            solver.get_veff(m, dm=cp.asarray(dm0))
            x, w = solver.grids.coords.get(), solver.grids.weights.get()
        b = aux.eval_gto("GTOval_sph_deriv1", x)
        ao = m.eval_gto("GTOval_sph_deriv1", x)
        if settings.get("all_electron"):
            r = np.linalg.norm(x[:, None, :] - m.atom_coords()[None, :, :], axis=2)
            vloc = -(1 / np.where(r == 0, np.inf, r)) @ m.atom_charges()
            external = (
                gto.intor_cross("int2c2e", aux, gto.fakemol_for_charges(m.atom_coords())) @ -m.atom_charges()
            )
        else:
            vloc = local_gth(x, m)
            external = (vloc * w) @ b[0]
        env = np.zeros((4, len(w)))
        for origin in m.atom_coords():
            rel = (x - origin) / 4.5
            e = (1 - (rel**2).sum(axis=1)).clip(min=0)
            env[0] += e**3
            env[1:] -= (6 / 4.5) * e**2 * rel.T
        volume = env[0] @ w
        cross_env = (w * env[0]) @ b[0] / volume
        w2 = w @ env[0] ** 2 / volume**2
        centered_gram = gram - np.outer(q, cross_env) - np.outer(cross_env, q) + w2 * np.outer(q, q)
        if density_fit:
            fit = df.addons.make_auxmol(m, tr.metadata["auxbasis"])
            cross = gto.intor_cross("int2c2e", fit, aux)
            eri = df.incore.aux_e2(m, fit, aosym="s1")
            metric = fit.intor("int2c2e")
        ni = dft.numint.NumInt()
        for i, step in enumerate(tr.steps):
            dm = step.density_in.matrices(m.nao)
            total = dm.sum(axis=0)
            if mode == "rks":
                rho = ni.eval_rho(m, ao, total, xctype="GGA", hermi=1)
                vxc = np.repeat(ni.eval_xc_eff("PBE", rho, deriv=1, xctype="GGA", spin=0)[1][None], 2, axis=0)
            else:
                rho = np.array([ni.eval_rho(m, ao, d, xctype="GGA", hermi=1) for d in dm])
                vxc = ni.eval_xc_eff("PBE", rho, deriv=1, xctype="GGA", spin=1)[1]
            raw = (vxc[:, 0] * w) @ b[0] + external
            for axis in range(1, 4):
                raw += (vxc[:, axis] * w) @ b[axis]
            if density_fit:
                h = np.linalg.solve(metric, np.einsum("ij,ijp->p", total, eri))
                raw += h @ cross
            else:
                raw += np.einsum("ij,ijp->p", total, direct)
            # Independent direct observation of the electrostatic potential on points.
            gauge_h = 0.0
            for start in range(0, len(w), 2048):
                sl = slice(start, start + 2048)
                if density_fit:
                    point = gto.fakemol_for_charges(x[sl])
                    hgrid = gto.intor_cross("int2c2e", point, fit) @ h
                else:
                    integrals = m.intor("int1e_grids", grids=x[sl])
                    hgrid = np.einsum("gij,ij->g", integrals, total)
                gauge_h += (w[sl] * env[0, sl]) @ hgrid
            gauge = (gauge_h + (env[0] * w) @ vloc + (vxc * env * w).sum(axis=(1, 2))) / volume
            np.testing.assert_allclose(p.vks_gauge_ha[i], gauge, atol=2e-6, rtol=0)
            for sigma, count in enumerate(counts):
                # The unoccupied fully polarized derivative is sensitive to CPU/GPU
                # LibXC regularization. Its label still contains the physical potential.
                np.testing.assert_allclose(
                    p.vks_moments[i, sigma] + p.vks_gauge_ha[i, sigma] * q,
                    raw[sigma],
                    atol=2e-6 if count else 1e-5,
                    rtol=0,
                )
            np.testing.assert_allclose(
                p.vks_coefficients[i] @ centered_gram, p.vks_moments[i], atol=4e-5, rtol=0
            )
            np.testing.assert_allclose(
                p.vks_envelope_coefficient[i], -(p.vks_coefficients[i] @ q) / volume, atol=1e-7
            )
            reconstructed_mean = (
                p.vks_coefficients[i] @ cross_env
                + p.vks_envelope_coefficient[i] * volume * w2
                + p.vks_constant_ha[i]
            )
            np.testing.assert_allclose(reconstructed_mean, p.vks_gauge_ha[i], atol=1e-7)
        return tr


class CPUProjectionTest(_RawLabelChecks, TestCase):
    def test_cpu_default_and_direct_integrals(self):
        atoms = [("H", (0, 0, 0)), ("H", (0.1, 0.0, 0.79))]
        tr = self.check_case(atoms, "rks", 0, 0, True, all_electron=True, device="cpu")
        self.assertEqual(tr.metadata["cached_potential_steps"], len(tr.steps))
        self.assertEqual(tr.metadata["device"], "cpu")
        self.assertNotIn("cupy", tr.metadata["versions"])
        direct = self.check_case(
            atoms,
            "uks",
            1,
            1,
            False,
            all_electron=True,
            device="cpu",
            basis="def2-svp",
            density_projection="charge",
            label_every=3,
        )
        self.assertEqual(direct.metadata["cached_potential_steps"], 0)

    def test_cpu_newton_and_label_stride(self):
        atoms = [("H", (0, 0, 0)), ("H", (0.1, 0.0, 0.82))]
        tr = self.check_case(
            atoms,
            "rks",
            0,
            0,
            True,
            all_electron=True,
            device="cpu",
            max_cycle=1,
            label_every=2,
            basis="def2-svp",
        )
        self.assertGreater(tr.metadata["newton_cycles"], 0)
        self.assertEqual(tr.metadata["cached_potential_steps"], 1)
        self.assertEqual([step.index for step in tr.steps], list(range(1, tr.metadata["scf_cycles"] + 1, 2)))


@skipUnless(os.environ.get("SCF_TRACES_TEST_GPU") == "1", "set SCF_TRACES_TEST_GPU=1 for GPU tests")
class GaussianPairTest(_RawLabelChecks, TestCase):
    def test_field_preserving_projection(self):
        from scf_traces.archive import load_trace, save_trace
        from scf_traces.gaussian import make_basis
        from scf_traces.scf import run_scf

        for element, charge, spin in [("He", 1, 0), ("H", 1, 1), ("O", 0, 1)]:
            atoms = [(element, (0, 0, 0)), ("H", (0.4, -0.3, 0.84))]
            with self.subTest(element=element), TemporaryDirectory() as directory:
                trace = run_scf(
                    atoms, charge=charge, spin=spin, label_every=2, density_projection="field_preserving"
                )
                path = Path(directory) / "field.npz"
                save_trace(path, trace)
                tr = load_trace(path)
                meta = tr.metadata["gaussian_projection"]
                self.assertEqual(meta["density_projection"], "field_preserving")
                self.assertLess(meta["max_spin_field_error_au"], 1e-8)
                mol = _molecule(tr)
                aux = make_basis(mol)
                outputs = [step.density_out for step in tr.steps] + [tr.final_density]
                dm = np.stack([d.matrices(mol.nao) for d in outputs])
                c = np.concatenate(
                    (tr.gaussian.density_coefficients, tr.gaussian.final_density_coefficients[None])
                )
                # Differentiate probe positions independently on both sides of the fit.
                xyz = mol.atom_coords()
                for axis in np.eye(3):
                    residual = []
                    for pos in (xyz - 1e-5 * axis, xyz + 1e-5 * axis):
                        ao = np.einsum("...ij,aij->...a", dm, mol.intor("int1e_grids", grids=pos))
                        fit = c @ gto.intor_cross("int2c2e", aux, gto.fakemol_for_charges(pos))
                        residual.append(ao - fit)
                    np.testing.assert_allclose((residual[1] - residual[0]) / 2e-5, 0, atol=2e-7)
                # The residual must be orthogonal to every feasible coefficient variation.
                q = np.zeros(aux.nao)
                for k in range(aux.nbas):
                    if aux.bas_angular(k) == 0:
                        (alpha,) = aux.bas_exp(k)
                        q[aux.ao_loc_nr()[k]] = (
                            gto.gto_norm(0, alpha) * (np.pi / alpha) ** 1.5 / np.sqrt(4 * np.pi)
                        )
                np.testing.assert_allclose(c @ q, np.broadcast_to(mol.nelec, c.shape[:2]), atol=1e-8)
                probe = gto.fakemol_for_charges(xyz)
                field = gto.intor_cross("int2c2e_ip1", probe, aux, comp=3).reshape(-1, aux.nao)
                feasible = null_space(np.vstack([q, field]))
                three = df.incore.aux_e2(mol, aux, intor="int3c1e", aosym="s1")
                rhs = np.einsum("...ij,ijk->...k", dm, three)
                np.testing.assert_allclose((c @ aux.intor("int1e_ovlp") - rhs) @ feasible, 0, atol=1e-8)

    def test_all_electron_raw_labels(self):
        atoms = [("H", (0, 0, 0)), ("H", (0, 0, 0.79))]
        self.check_case(atoms, "rks", 0, 0, True, all_electron=True)
        self.check_case(atoms, "uks", 1, 1, False, all_electron=True, basis="def2-svp")
        self.check_case(atoms, "rks", 0, 0, True, all_electron=True, density_projection="charge")

    def test_rks_newton_nonconsecutive_labels(self):
        tr = self.check_case(
            [("He", (0, 0, 0)), ("H", (0, 0, 0.85))], "rks", 1, 0, True, max_cycle=1, label_every=2
        )
        self.assertGreater(tr.metadata["newton_cycles"], 0)

    def test_uks_broken_symmetry_direct(self):
        self.check_case(
            [("H", (0, 0, 0)), ("H", (0, 0, 3.0))], "uks", 0, 0, False, broken_symmetry=True, label_every=3
        )

    def test_uks_density_fitting_empty_beta(self):
        self.check_case([("H", (0, 0, 0)), ("H", (0, 0, 1.05))], "uks", 1, 1, True, label_every=2)

    def test_df_coulomb_fallback_matches_live_expansion(self):
        from scf_traces import gaussian
        from scf_traces.scf import run_scf

        atoms = [("H", (0, 0, 0)), ("H", (0, 0, 0.741))]
        live = run_scf(atoms)
        with patch.object(gaussian._Capture, "observe_charge", lambda self, method: method):
            replay = run_scf(atoms)
        self.assertEqual(live.metadata["gaussian_projection"]["live_df_charge_steps"], len(live.steps))
        self.assertEqual(replay.metadata["gaussian_projection"]["live_df_charge_steps"], 0)
        np.testing.assert_allclose(replay.gaussian.vks_moments, live.gaussian.vks_moments, atol=1e-7, rtol=0)
        np.testing.assert_allclose(
            replay.gaussian.vks_gauge_ha, live.gaussian.vks_gauge_ha, atol=1e-8, rtol=0
        )
        np.testing.assert_allclose(
            replay.gaussian.density_coefficients, live.gaussian.density_coefficients, atol=2e-7
        )

    def test_cli_opt_out(self):
        from scf_traces.archive import load_trace
        from scf_traces.cli import main

        with TemporaryDirectory() as directory:
            xyz = Path(directory) / "h2.xyz"
            xyz.write_text("2\nH2\nH 0 0 0\nH 0 0 0.741\n")
            path = xyz.with_suffix(".npz")
            self.assertEqual(main(["run", str(xyz), "--output", str(path), "--no-gaussian-coefficients"]), 0)
            self.assertIsNone(load_trace(path).gaussian)

    def test_gpu_coulomb_gauge_for_contracted_spherical_shells(self):
        import cupy as cp

        from scf_traces.gaussian import _weighted_coulomb

        shells = [[degree, [0.4, 0.8, 0.2], [1.3, 0.3, 0.7]] for degree in range(5)]
        aux = gto.M(atom="C 0 0 0; C 0 0 1", basis={"C": shells}, verbose=0)
        points = np.vstack([aux.atom_coords(), np.random.default_rng(12).normal(size=(30, 3)) * 2])
        charges = np.linspace(-0.5, 1, len(points))
        charges[4] = 0
        expected = charges @ gto.intor_cross("int2c2e", gto.fakemol_for_charges(points), aux)
        actual = _weighted_coulomb(aux, cp.asarray(points), cp.asarray(charges)).get()
        np.testing.assert_allclose(actual, expected, atol=1e-10, rtol=1e-10)
