# SCF-Traces

In Kohn–Sham density functional theory (KS-DFT), a molecular calculation samples the potential-to-density map many times before it converges. **SCF-Traces saves those intermediate solves as spin-resolved training data.** It uses PySCF or GPU4PySCF to generate restricted and unrestricted PBE trajectories for [NeuralPFT](https://github.com/dkhan42/neuralpft) and other electronic structure models.

At each saved self-consistent field (SCF) step, the input spin densities define a KS Hamiltonian for each spin channel. Diagonalizing it gives both the occupied eigenvalue sum and the output spin density.

```math
(\rho_\alpha^{\rm in},\rho_\beta^{\rm in})
\longrightarrow \hat H_{s,\sigma}
\longrightarrow
\begin{cases}
\displaystyle \mathcal E_\sigma=\sum_{i=1}^{N_\sigma}\varepsilon_{i\sigma},\\[6pt]
\displaystyle \rho_\sigma^{\rm out}(\mathbf r)=\sum_{i=1}^{N_\sigma}|\psi_{i\sigma}(\mathbf r)|^2 .
\end{cases}
```

These labels come from the same **unmixed** KS matrix. This pairing lets a model learn both the value of the eigenvalue sum and its functional derivative, the spin density. When the solver uses DIIS extrapolation, the input density at the next step can differ from the output density of the current potential.

Each compressed NumPy archive contains one geometry and electronic state. It includes the input and output density matrices in compact form, Gaussian training labels, the final density and total energy. The [water example](examples/README.md) shows how to generate and inspect trajectories for a neutral singlet and a doublet cation.

## Installation

Use a fresh Python 3.12 environment. The base installation supports all-electron calculations on CPU.

```bash
python -m pip install .
```

For an NVIDIA GPU on Linux with a CUDA 12 compatible driver, install the GPU extra instead. The check below adds a missing cuSOLVER library link inside the active virtual environment if needed.

```bash
python -m pip install '.[cuda12]'
python -m scf_traces.cuda --link
```

## Reference calculations

| Reference | Orbitals | Device | Default Gaussian density fit |
|---|---|---|---|
| GTH-PBE (default) | GTH-TZVP | GPU | Spin populations |
| All-electron PBE | σTZHF | CPU or GPU | Spin populations and electronic fields at nuclei |

Both fits conserve the population of each spin channel. The all-electron fit also preserves the electronic field at every nucleus, so electronic Hellmann–Feynman forces can be computed from the fitted density. Use `--forces` to save the forces of the final reference state separately.

XYZ coordinates use angstrom. Set `--charge` to the molecular charge and `--spin` to $N_\alpha-N_\beta$. The default mode chooses restricted KS (RKS) at zero spin projection and unrestricted KS (UKS) otherwise. Use `--mode uks` to allow distinct spin densities at zero spin projection.

## Generate trajectories

Use `run` for one geometry or `batch` for a CSV manifest. The default GPU calculation uses GTH pseudopotentials. Add `--all-electron --device cpu` for all-electron PySCF on CPU.

```bash
scf-traces run molecule.xyz --output data/molecule.npz
scf-traces batch molecules.csv --output-root data
```

Each [manifest](examples/molecules.csv) row specifies `id,xyz,charge,spin,mode,output`. XYZ paths are relative to the CSV file. Output paths are relative to `--output-root`. Give each case a unique ID and output path. Check `batch-logs/` for convergence and failures.

## Gaussian training labels

The archive pairs moments of the local KS spin potential with coefficients of the output density in the same atom-centred Gaussian basis $\{g_i\}$.

```math
m_{i\sigma}=\int g_i(\mathbf r)\,[v_{s,\sigma}(\mathbf r)-\bar v_{s,\sigma}]\,d\mathbf r,
\qquad
\rho_\sigma^{\rm out}(\mathbf r)\simeq\sum_i c_{i\sigma}g_i(\mathbf r).
```

The stored gauge $\bar v_{s,\sigma}$ is a spatial average weighted by atom-centred envelopes. Subtracting it makes the moments invariant to constant shifts of the potential. For GTH, the reference Hamiltonian also includes the nonlocal pseudopotential operator.

Here $T$ counts labelled steps and $M$ counts Gaussian functions. Spin channels are ordered alpha, beta. RKS archives store identical spin channels, each with half the electron count.

| Archive array | Shape | Meaning |
|---|---|---|
| `steps`, `gaussian_steps` | `(T,)` | Matching SCF step indices |
| `vks_moments` | `(T, 2, M)` | Centred potential moments |
| `vks_gauge_ha` | `(T, 2)` | Removed potential averages in hartree |
| `band_energy_ha` | `(T, 2)` | Occupied KS eigenvalue sums in hartree |
| `density_coefficients` | `(T, 2, M)` | Fitted output spin densities |
| `final_density_coefficients` | `(2, M)` | Independently fitted final spin densities |
| `total_energy_ha` | Scalar | Final reference total energy in hartree |

Archive coordinates use bohr, energies use hartree and forces use hartree per bohr. The Gaussian shells and fitting conventions are recorded in `trace.metadata["gaussian_projection"]`.

Keep the default Gaussian labels and save every step for NeuralPFT training. NeuralPFT-R uses differences between consecutive steps within a trajectory. See [reading a trace](examples/README.md#read-a-trajectory) for the Python interface and [archive.py](src/scf_traces/archive.py) for the complete schema.

## Tests

```bash
python -m pip install '.[test]'
python -m pytest -q
```

Set `SCF_TRACES_TEST_GPU=1` to include GPU tests.

## License

A license for noncommercial academic research is planned. Until then, all rights not otherwise granted are reserved.

Third-party components remain subject to their respective licenses. See the [σTZHF basis set notice](src/scf_traces/data/NOTICE.txt).
