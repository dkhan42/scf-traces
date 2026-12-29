"""All-electron weak PBE moments on the CPU PySCF solver's quadrature."""

from collections import deque
from contextlib import contextmanager

import numpy as np
from pyscf import gto
from pyscf.df.incore import LINEAR_DEP_THR
from scipy.linalg import cho_factor, cho_solve

from . import all_electron
from .gaussian import GaussianProjection, _envelope, _moments_of_dm, _observe


class _CPUCapture:
    """Copy the unweighted XC derivatives from successive PySCF quadrature blocks."""

    def __init__(self, mf, ns):
        self.mf = mf
        self.ns = ns
        self.xc = None
        self.offset = 0

    def observe(self, original):
        def evaluate(code, rho, *args, **kwargs):
            result = original(code, rho, *args, **kwargs)
            values = result[1]
            if self.xc is None:  # The initial get_veff also builds the grid.
                self.xc = np.empty((self.ns, 4, len(self.mf.grids.weights)))
            if (
                code.upper() != "PBE"
                or kwargs.get("deriv") != 1
                or kwargs.get("spin") != self.xc.shape[0] - 1
            ):
                raise RuntimeError("Unexpected CPU XC call while labeling PBE input")
            end = self.offset + values.shape[-1]
            self.xc[..., self.offset : end] = values
            self.offset = end
            return result

        return evaluate

    @contextmanager
    def during_solve(self):
        with _observe(self.mf._numint, "eval_xc_eff", self.observe):
            yield
        if self.xc is None or self.offset != self.xc.shape[-1]:
            raise RuntimeError("Incomplete CPU PBE quadrature while labeling raw solves")


class CPUFields:
    """Keep unmixed potentials from DF-PBE iterations for raw label replay.

    PySCF builds the next potential before invoking the DIIS callback. Match
    its input by object identity, never by cycle count. Missing entries,
    including Newton inputs, fall back to an ordinary get_veff call.
    """

    def __init__(self, mf, restricted, gaussian_coefficients):
        self.mf = mf
        self.ns = 1 if restricted else 2
        self.gaussian = gaussian_coefficients
        self.pending = deque(maxlen=2)
        self.saved = {}
        self.remaining = min(512 << 20, int(mf.max_memory * 1e5))

    def observe(self, original):
        def build(mol, dm, *args, **kwargs):
            if self.remaining <= 0:
                return original(mol, dm, *args, **kwargs)
            fields = _CPUCapture(self.mf, self.ns) if self.gaussian else None
            if fields is None:
                potential = original(mol, dm, *args, **kwargs)
            else:
                with fields.during_solve():
                    potential = original(mol, dm, *args, **kwargs)
            self.pending.append((dm, np.asarray(potential), fields))
            return potential

        return build

    def during_scf(self):
        return _observe(self.mf, "get_veff", self.observe)

    def save(self, index, density):
        for dm, potential, fields in self.pending:
            if dm is density:
                size = potential.nbytes + (fields.xc.nbytes if fields is not None else 0)
                self.remaining -= size
                if self.remaining >= 0:
                    self.saved[index] = potential.copy(), fields
                return


class CPUGaussianProjection(GaussianProjection):
    """Use native PySCF shell order. The density fit and archive code are shared."""

    def __init__(self, mf, restricted):
        self._initialize(mf, restricted, np)
        self.external = all_electron.nuclear_moments(mf.mol, self.aux)

    def capture(self):
        return _CPUCapture(self.mf, self.ns)

    def reduce(self, indexed):
        mol, aux = self.mf.mol, self.aux
        self.indices.extend(i for i, _ in indexed)
        self.charges.extend([None] * len(indexed))
        raw = np.zeros((len(indexed), self.ns, aux.nao))
        raw_flat = raw.reshape(-1, aux.nao)
        gauge = np.zeros((len(indexed), self.ns))
        if not self.initialized:
            self.volume = self.env_norm = self.gauge_ext = 0.0
            self.cross = np.zeros(aux.nao)
            if self.fitting is None:
                self.gauge_ao = np.zeros((mol.nao, mol.nao))
            else:
                self.gauge_fit = np.zeros(self.fitting.auxmol.nao)
        # Direct Coulomb gauge evaluation also needs one AO pair per grid point.
        columns = max(4 * aux.nao, mol.nao**2 if self.fitting is None else self.fitting.auxmol.nao)
        tile = max(1, min(4096, (128 << 20) // (8 * columns)))
        for start in range(0, len(self.grid.weights), tile):
            sl = slice(start, start + tile)
            x, w = self.grid.coords[sl], self.grid.weights[sl]
            b = aux.eval_gto("GTOval_sph_deriv1", x)
            env = _envelope(x, self.centers)
            vals = np.stack([v.xc[..., sl] for _, v in indexed])
            vals *= w
            for axis in range(4):
                raw_flat += vals[:, :, axis].reshape(-1, len(w)) @ b[axis]
            gauge += (vals * env).sum(axis=(-2, -1))
            if not self.initialized:
                weighted = w * env[0]
                self.volume += weighted.sum()
                self.env_norm += weighted @ env[0]
                self.gauge_ext += weighted @ all_electron.nuclear_potential(
                    x, self.centers, mol.atom_charges()
                )
                self.cross += weighted @ b[0]
                if self.fitting is None:
                    self.gauge_ao += np.einsum("g,gij->ij", weighted, mol.intor("int1e_grids", grids=x))
                else:
                    probes = gto.fakemol_for_charges(x)
                    self.gauge_fit += weighted @ gto.intor_cross("int2c2e", probes, self.fitting.auxmol)
        self.initialized = True
        self.raw_batches.append(raw)
        self.gauge_batches.append(gauge)

    def _hartree(self, steps):
        mol = self.mf.mol
        dm = np.stack([step.density_in.matrices(mol.nao).sum(axis=0) for step in steps])
        if self.fitting is None:
            moments = _moments_of_dm(mol, self.aux, dm, "int3c2e", xp=np)
            return moments, dm.reshape(len(dm), -1) @ self.gauge_ao.ravel()
        # Recover the J expansion for every label in one batched Coulomb-metric solve.
        aux = self.fitting.auxmol
        rhs = _moments_of_dm(mol, aux, dm, "int3c2e", xp=np)
        metric = aux.intor_symmetric("int2c2e")
        try:
            charge = cho_solve(cho_factor(metric, lower=True), rhs.T).T
        except np.linalg.LinAlgError:
            values, vectors = np.linalg.eigh(metric)
            keep = values > LINEAR_DEP_THR
            dual = vectors[:, keep] / np.sqrt(values[keep])
            charge = (rhs @ dual) @ dual.T
        return charge @ gto.intor_cross("int2c2e", aux, self.aux), charge @ self.gauge_fit
