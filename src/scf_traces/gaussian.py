"""Matched Gaussian potential inputs and spin-density targets for raw KS labels."""

from __future__ import annotations

import math
from contextlib import ExitStack, contextmanager

import numpy as np
from pyscf import df, gto
from scipy.special import erf, gamma

from . import all_electron
from .archive import GaussianPairs
from .scf import _array_module, _host, _resolve_projection

TEMPLATE = "6-31G(2df,p)"
BETA = 2.5
GAUGE_RADIUS = 4.5  # Bohr, radius of the geometric gauge
RCOND = 1e-12


def make_basis(mol):
    template = gto.M(
        atom=mol.atom, unit=mol.unit, basis=TEMPLATE, charge=mol.charge, spin=mol.spin, verbose=0
    )
    basis = df.aug_etb(template, beta=BETA)
    for shells in basis.values():
        minima = {}
        for angular, (exponent, _) in shells:
            minima[angular] = min(exponent, minima.get(angular, exponent))
        shells.extend([angular, [exponent / BETA, 1.0]] for angular, exponent in sorted(minima.items()))
    return df.addons.make_auxmol(mol, basis)


def _charge_vector(aux, *, xp=None):
    if xp is None:
        import cupy as xp

    q = np.zeros(aux.nao)
    offsets = aux.ao_loc_nr()
    for shell in range(aux.nbas):
        if aux.bas_angular(shell) == 0:
            (alpha,) = aux.bas_exp(shell)
            normal = gto.gto_norm(0, alpha) / math.sqrt(4 * math.pi)
            q[offsets[shell]] = normal * (math.pi / alpha) ** 1.5
    return xp.asarray(q)


def _dual(matrix):
    xp = _array_module(matrix)
    values, vectors = xp.linalg.eigh(matrix)
    if float(values[0]) < -1e-9 * float(values[-1]):
        raise RuntimeError("Indefinite Gaussian overlap metric")
    keep = values > RCOND * values[-1]
    return vectors[:, keep] / xp.sqrt(values[keep])


def _preserve_fields(mol, aux, dm, density, dual):
    """Match each AO spin density's electric field at all nuclei in the charge null space."""
    xp = _array_module(density)
    xyz = mol.atom_coords()
    # Positive number density gives E_A = integral rho(r) (r-R_A) / |r-R_A|^3 dr.
    # Integrate by parts on the Gaussian. No nuclear charge or GTH operator enters here.
    probes = gto.fakemol_for_charges(xyz)
    field = gto.intor_cross("int2c2e_ip1", aux, probes, comp=3).transpose(2, 0, 1)
    field = xp.asarray(field.reshape(-1, aux.nao))
    target = all_electron.electronic_field(mol, dm)
    # The final row holds the terminal AO density. RKS stores just one half.
    terminal_field = target[-1].sum(axis=0) * (2 if dm.shape[1] == 1 else 1)
    target = xp.asarray(target.reshape(-1, 3 * mol.natm))
    rows = density.reshape(-1, aux.nao)
    # dual.T @ S @ dual = I and q @ dual = 0. The minimum-norm correction in
    # this basis minimizes spatial L2 subject to both constraints. One SVD per geometry.
    residual = target - rows @ field.T
    correction = xp.linalg.lstsq(field @ dual, residual.T, rcond=RCOND)[0]
    fitted = rows + correction.T @ dual.T
    error = float(xp.max(xp.abs(fitted @ field.T - target)))
    if not math.isfinite(error) or error > 1e-8:
        raise RuntimeError(
            f"Gaussian density projection cannot preserve electronic fields (max error {error:g} au)"
        )
    return fitted.reshape(density.shape), error, terminal_field


def _envelope(x, centers):
    """Geometric gauge function and its Cartesian gradient on the SCF quadrature."""
    xp = _array_module(x)
    grid = xp.zeros((4, len(x)))
    for center in centers:
        u = (x - center) / GAUGE_RADIUS
        q = (u * u).sum(axis=1)
        t = xp.minimum(q, 1)
        edge = 1 - t
        grid[0] += edge**3
        grid[1:] -= (6 / GAUGE_RADIUS) * u.T * edge**2
    return grid


def _weighted_coulomb(aux, coords, weights):
    """Integrate the potentials of spherical Gaussian shells against point charges on GPU.

    A primitive N*r^l*Y_lm*exp(-a*r^2) has Coulomb potential
    (2*pi/a)*N*r^l*Y_lm*F_l(a*r^2). Use the same real harmonics and contraction
    normalization as PySCF. Reduce over grid points before contracting shells.
    """
    import cupy as cp
    from cupyx.scipy.special import gammainc
    from scipy.linalg import block_diag

    indices = cp.flatnonzero(weights != 0)
    coords, weights = coords[indices], weights[indices]
    out = cp.zeros(aux.nao)
    offsets = aux.ao_loc_nr()
    for atom, (lo, hi, _, _) in enumerate(aux.aoslice_by_atom()):
        center = cp.asarray(aux.atom_coord(atom))
        groups = {}
        for shell in range(lo, hi):
            groups.setdefault(aux.bas_angular(shell), []).append(shell)
        for degree, shells in groups.items():
            alpha = cp.asarray(np.concatenate([aux.bas_exp(sh) for sh in shells]))
            coefficients = cp.asarray(
                block_diag(
                    *[aux.bas_ctr_coeff(sh) * gto.gto_norm(degree, aux.bas_exp(sh))[:, None] for sh in shells]
                )
            )
            orders = [
                (i, j, degree - i - j) for i in range(degree, -1, -1) for j in range(degree - i, -1, -1)
            ]
            transform = cp.asarray(gto.cart2sph(degree))
            ncomponents = 2 * degree + 1
            integral = cp.zeros((len(alpha), ncomponents))
            tile = max(1, min(65536, (24 << 20) // (8 * (len(alpha) + len(orders)))))
            for start in range(0, len(coords), tile):
                sl = slice(start, start + tile)
                rel = coords[sl] - center
                rr = (rel * rel).sum(axis=1)
                cart = cp.stack(
                    [rel[:, 0] ** i * rel[:, 1] ** j * rel[:, 2] ** k for i, j, k in orders], axis=1
                )
                angular = (cart @ transform) * weights[sl, None]
                t = rr[:, None] * alpha
                power = degree + 0.5
                boys = cp.where(
                    t < 1e-6,
                    1 / (2 * degree + 1) - t / (2 * degree + 3),
                    0.5 * gamma(power) * gammainc(power, t) / cp.maximum(t, 1e-6) ** power,
                )
                integral += boys.T @ angular
            contracted = coefficients.T @ ((2 * math.pi / alpha)[:, None] * integral)
            columns = np.concatenate([np.arange(offsets[sh], offsets[sh + 1]) for sh in shells])
            out[columns] = contracted.ravel()
    return out


def _moments_of_dm(mol, aux, matrices, integral, *, xp=None):
    """Contract batched symmetric D with shell tiles of libcint three-center integrals."""
    if xp is None:
        import cupy as xp

    i, j = np.tril_indices(mol.nao)
    packed = xp.asarray(matrices[..., i, j] * np.where(i == j, 1.0, 2.0))
    result = xp.empty((*packed.shape[:-1], aux.nao))
    offsets = aux.ao_loc_nr()
    budget = 64 << 20
    if xp is not np:
        free, _ = xp.cuda.runtime.memGetInfo()
        budget = min(budget, free // 8)
    max_columns = max(1, budget // (8 * len(i)))
    lo = 0
    while lo < aux.nbas:
        hi = max(lo + 1, int(np.searchsorted(offsets, offsets[lo] + max_columns, side="right") - 1))
        block = df.incore.aux_e2(
            mol, aux, intor=integral, aosym="s2ij", shls_slice=(0, mol.nbas, 0, mol.nbas, lo, hi)
        )
        if xp is np:
            shape = (*packed.shape[:-1], block.shape[-1])
            values = (packed.reshape(-1, len(i)) @ block).reshape(shape)
        else:
            values = packed @ xp.asarray(block)
        result[..., offsets[lo] : offsets[hi]] = values
        lo = hi
    return result


@contextmanager
def _observe(obj, name, wrapper):
    # Only replace a method on this solver instance. Restore even after a failed solve.
    previous = vars(obj).get(name)
    setattr(obj, name, wrapper(getattr(obj, name)))
    try:
        yield
    finally:
        if previous is None:
            delattr(obj, name)
        else:
            setattr(obj, name, previous)


class _Capture:
    def __init__(self, mf, restricted):
        self.mf = mf
        self.restricted = restricted
        self.xc = {}
        self.df_charge = None

    def observe_xc(self, original):
        import cupy as cp
        from gpu4pyscf.dft import numint

        def call(code, rho, *args, **kwargs):
            result = original(code, rho, *args, **kwargs)
            device = cp.cuda.Device().id
            n = len(self.mf.grids.weights)
            start, stop = numint.gen_grid_range(n, device)
            ns = 1 if self.restricted else 2
            if (
                device in self.xc
                or code.upper() != "PBE"
                or kwargs.get("deriv") != 1
                or kwargs.get("spin") != int(not self.restricted)
                or rho.size != ns * 4 * (stop - start)
            ):
                raise RuntimeError("Unexpected XC call while labeling raw PBE input")
            # RKS multiplies vxc in place; copy before returning to the solver. Host
            # staging also joins per-device streams safely for multi-GPU quadrature.
            self.xc[device] = result[1].reshape(ns, 4, stop - start).get()
            return result

        return call

    def observe_charge(self, original):
        def call(vector, *args, **kwargs):
            # The ordinary-basis DF expansion immediately before the J engine
            # transforms it to sorted primitive coordinates for the second pass.
            if self.df_charge is not None:
                raise RuntimeError("Repeated DF Coulomb build for a single raw label")
            self.df_charge = vector.get().reshape(-1)
            return original(vector, *args, **kwargs)

        return call

    @contextmanager
    def during_solve(self):
        with ExitStack() as stack:
            stack.enter_context(_observe(self.mf._numint, "eval_xc_eff", self.observe_xc))
            fitting = getattr(self.mf, "with_df", None)
            engine = getattr(fitting, "j_engine", None)
            if engine is not None and fitting._cderi is None:
                stack.enter_context(_observe(engine.auxmol, "apply_C_dot", self.observe_charge))
            yield
        if sum(v.shape[-1] for v in self.xc.values()) != len(self.mf.grids.weights):
            raise RuntimeError("Missing XC quadrature partition for a raw Gaussian label")


class GaussianProjection:
    def __init__(self, mf, restricted):
        import cupy as cp
        from gpu4pyscf.dft import numint

        self._initialize(mf, restricted, cp)
        self.ni = numint.NumInt().build(self.aux, None)

    def _initialize(self, mf, restricted, xp):
        self.mf, self.restricted = mf, restricted
        self.ns = 1 if restricted else 2
        self.aux = make_basis(mf.mol)
        self.fitting = getattr(mf, "with_df", None)
        self.grid = mf.grids
        self.centers = xp.asarray(mf.mol.atom_coords())
        self.q = _charge_vector(self.aux, xp=xp)
        self.gram = xp.asarray(self.aux.intor("int1e_ovlp"))
        self.raw_batches = []
        self.gauge_batches = []
        self.charges = []
        self.indices = []
        self.initialized = False
        # Batch by field bytes, independently of the inexpensive per-step AO factors.
        row_bytes = len(self.grid.weights) * 8 * 4 * self.ns
        self.batch_size = max(1, (192 << 20) // max(1, row_bytes))

    def capture(self):
        return _Capture(self.mf, self.restricted)

    def reduce(self, indexed):
        """One GPU evaluation of auxiliary functions per grid tile for a batch of raw solves."""
        import cupy as cp

        aux, ns, w = self.aux, self.ns, self.grid.weights
        num = len(indexed)
        vxc = np.stack(
            [
                np.concatenate([v.xc[d] for d in sorted(v.xc)], axis=-1)
                if len(v.xc) > 1
                else next(iter(v.xc.values()))
                for _, v in indexed
            ]
        )
        self.indices.extend(index for index, _ in indexed)
        self.charges.extend(v.df_charge for _, v in indexed)
        opt = self.ni.gdftopt
        raw = cp.zeros((num, ns, opt._sorted_mol.nao))
        gauge = cp.zeros((num, ns))
        first = not self.initialized
        if first:
            self.volume, self.env_norm, self.gauge_ext = cp.zeros(3)
            cross = cp.zeros(opt._sorted_mol.nao)
            # Only GTH uses grid integration for the external moments.
            external = cp.zeros_like(cross) if self.mf.mol._pseudo else None
            if external is None:
                self.external = cp.asarray(all_electron.nuclear_moments(self.mf.mol, aux))
                nuclear_charges = self.mf.mol.atom_charges()
            if self.fitting is not None:
                gauge_weights = cp.empty_like(w)
            else:
                from gpu4pyscf.gto.int3c1e import VHFOpt, int1e_grids

                coulomb_opt = VHFOpt(self.mf.mol).build(aosym=True)
                self.gauge_ao = cp.zeros((self.mf.mol.nao, self.mf.mol.nao))
        free, _ = cp.cuda.runtime.memGetInfo()
        # eval_ao also allocates sorted AO buffers. Bound scratch independently of grid size.
        nfit = self.fitting.auxmol.nao if self.fitting is not None else 0
        tile = max(1, min(8192, free // (8 * 8 * (12 * aux.nao + 3 * nfit + 8 * num * ns))))
        for start in range(0, len(w), tile):
            sl = slice(start, min(start + tile, len(w)))
            x, wt = self.grid.coords[sl], w[sl]
            b = self.ni.eval_ao(opt._sorted_mol, x, deriv=1, gdftopt=opt, transpose=False)
            env = _envelope(x, self.centers)
            vals = cp.asarray(np.ascontiguousarray(vxc[..., sl])) * wt
            for axis in range(4):
                raw += vals[:, :, axis] @ b[axis].T
            gauge += (vals * env).sum(axis=(-2, -1))
            if first:
                if external is None:
                    v = all_electron.nuclear_potential(x, self.centers, nuclear_charges, xp=cp)
                else:
                    v = local_gth(x, self.mf.mol, xp=cp, centers=self.centers)
                    external += b[0] @ (v * wt)
                weighted = wt * env[0]
                self.volume += weighted.sum()
                self.env_norm += weighted @ env[0]
                self.gauge_ext += weighted @ v
                cross += b[0] @ weighted
                if self.fitting is not None:
                    gauge_weights[sl] = weighted
                else:
                    inside = cp.flatnonzero(weighted != 0)
                    if len(inside):
                        self.gauge_ao += int1e_grids(
                            self.mf.mol, x[inside], charges=weighted[inside], intopt=coulomb_opt
                        )
        # Undo AO sorting once on the reduced moments, not on every grid point.
        transform = cp.asarray(opt.coeff)
        if first:
            self.cross = cross @ transform
            if external is not None:
                self.external = external @ transform
            if self.fitting is not None:
                self.gauge_fit = _weighted_coulomb(self.fitting.auxmol, self.grid.coords, gauge_weights)
        self.initialized = True
        self.raw_batches.append(raw @ transform)
        self.gauge_batches.append(gauge)

    def _hartree(self, steps):
        import cupy as cp

        mol = self.mf.mol
        fitting = self.fitting
        indices = [i for i, c in enumerate(self.charges) if c is None]
        if indices:
            dm = np.stack([steps[i].density_in.matrices(mol.nao).sum(axis=0) for i in indices])
        if fitting is None:
            moments = _moments_of_dm(mol, self.aux, dm, "int3c2e")
            gauge = cp.asarray(dm).reshape(len(dm), -1) @ self.gauge_ao.ravel()
            return moments, gauge
        if indices:
            # The solver can instead use cached whitened three-center integrals
            # (e.g. after Newton). Recover J's expansion with the same Coulomb metric.
            from cupyx.scipy.linalg import solve_triangular
            from gpu4pyscf.df.df import LINEAR_DEP_THR

            rhs = _moments_of_dm(mol, fitting.auxmol, dm, "int3c2e")
            decomp = fitting._cd_j2c
            if decomp is None:
                metric = cp.asarray(fitting.auxmol.intor("int2c2e"))
                import cupyx

                try:
                    with cupyx.errstate(linalg="raise"):
                        decomp = cp.linalg.cholesky(metric), "cd"
                except cp.linalg.LinAlgError:
                    ev, vec = cp.linalg.eigh(metric)
                    keep = ev > LINEAR_DEP_THR
                    decomp = vec[:, keep] / cp.sqrt(ev[keep]), "eig"
            factor, tag = decomp
            if tag == "cd":
                low = solve_triangular(factor, rhs.T, lower=True)
                coeff = solve_triangular(factor.T, low, lower=False).T
            else:
                coeff = (rhs @ factor) @ factor.T
            for i, c in zip(indices, coeff.get(), strict=True):
                self.charges[i] = c
        charge = cp.asarray(np.stack(self.charges))
        cross = cp.asarray(gto.intor_cross("int2c2e", fitting.auxmol, self.aux))
        return charge @ cross, charge @ self.gauge_fit

    def finish(self, steps, terminal, *, density_projection=None):
        xp = _array_module(self.q)
        density_projection = _resolve_projection(density_projection, all_electron=not self.mf.mol._pseudo)
        if self.indices != [s.index for s in steps] or len(set(self.indices)) != len(steps):
            raise RuntimeError("Raw KS solves and Gaussian projection indices differ")
        captured_charges = sum(c is not None for c in self.charges)
        hartree, gauge_hartree = self._hartree(steps)
        raw = xp.concatenate(self.raw_batches) + self.external + hartree[:, None, :]
        gauge = xp.concatenate(self.gauge_batches) + self.gauge_ext
        gauge += gauge_hartree[:, None]
        gauge /= self.volume
        q, gram = self.q, self.gram
        moments = raw - gauge[..., None] * q
        # b_i - q_i W, with W the normalized geometric envelope.
        cross = self.cross / self.volume
        w2 = self.env_norm / self.volume**2
        dual = _dual(gram - xp.outer(q, cross) - xp.outer(cross, q) + w2 * xp.outer(q, q))
        amplitudes = (moments @ dual) @ dual.T
        env_coeff = -(amplitudes @ q) / self.volume
        constant = gauge - amplitudes @ (cross - q * w2)
        # Fit all occupied output densities plus the terminal density independently;
        # RKS solves just once per spatial density and archives two half-density channels.
        outputs = [s.density_out for s in steps] + [terminal]
        dm = np.stack([d.matrices(self.mf.mol.nao)[: self.ns] for d in outputs])
        rhs = _moments_of_dm(self.mf.mol, self.aux, dm, "int3c1e", xp=xp)
        # Householder basis for the null space of the electron-count constraint.
        h = q / xp.linalg.norm(q)
        h[0] += 1 if float(h[0]) >= 0 else -1
        z = xp.eye(len(q))[:, 1:] - (2 / (h @ h)) * xp.outer(h, h[1:])
        dual = z @ _dual(z.T @ gram @ z)
        counts = xp.asarray(self.mf.mol.nelec[: self.ns])
        base = counts[:, None] * q / (q @ q)
        density = base + ((rhs - base @ gram) @ dual) @ dual.T
        if density_projection == "field_preserving":
            density, field_error, terminal_field = _preserve_fields(self.mf.mol, self.aux, dm, density, dual)
        if float(abs(density @ q - counts).max()) > 1e-7:
            raise RuntimeError("Gaussian density projection lost spin electron count")

        def both(value):
            value = _host(value)
            return np.repeat(value, 2, axis=1) if self.restricted else value

        ds = both(density)
        pairs = GaussianPairs(
            np.asarray(self.indices, dtype=np.int64),
            both(moments),
            both(gauge),
            both(amplitudes),
            both(env_coeff),
            both(constant),
            ds[:-1],
            ds[-1],
        )
        meta = dict(
            format_version=1,
            basis="gaussian-plus-diffuse",
            template=TEMPLATE,
            beta=BETA,
            n_functions=self.aux.nao,
            spherical_order="PySCF real spherical, shell-major",
            shells=[
                [int(self.aux.bas_atom(i)), int(self.aux.bas_angular(i)), float(self.aux.bas_exp(i)[0])]
                for i in range(self.aux.nbas)
            ],
            gauge="sum of cubic cutoff envelopes",
            gauge_radius_bohr=GAUGE_RADIUS,
            gauge_volume_bohr3=float(self.volume),
            relative_eigenvalue_cutoff=RCOND,
            density_fit="analytic spin-charge-constrained L2",
            potential_fit="centered weak PBE moments",
            hartree="solver_df" if self.fitting is not None else "direct",
            live_df_charge_steps=captured_charges,
            label_source="unmixed physical KS diagonalization",
        )
        if not self.mf.mol._pseudo:
            meta["external_moments"] = "analytic point-nucleus Coulomb"
            if density_projection == "field_preserving":
                meta["final_electronic_field_au"] = terminal_field.tolist()
        if density_projection == "field_preserving":
            meta.update(
                density_projection=density_projection,
                density_fit="analytic spin-charge and field-constrained L2",
                max_spin_field_error_au=field_error,
            )
        return pairs, meta


def local_gth(points, mol, *, xp=np, centers=None):
    error_function = erf
    if xp is not np:
        from cupyx.scipy.special import erf as error_function
    if centers is None:
        centers = xp.asarray(mol.atom_coords())
    potential = xp.zeros(len(points))
    for a, center in enumerate(centers):
        _, radius, _, coeff, *_ = mol._pseudo[mol.atom_symbol(a)]
        q = xp.sum((points - center) ** 2, axis=1) / radius**2
        x = xp.sqrt(q)
        soft = xp.where(
            x > 0, error_function(x / math.sqrt(2)) / xp.where(x > 0, x, 1), math.sqrt(2 / math.pi)
        )
        potential -= mol.atom_charge(a) * soft / radius
        if len(coeff):
            poly = coeff[-1]
            for c in reversed(coeff[:-1]):
                poly = poly * q + c
            potential += poly * xp.exp(-0.5 * q)
    return potential
