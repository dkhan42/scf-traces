# Water and its doublet cation

Use one [water geometry](water.xyz) to see how the training labels change when one electron is removed. Run the commands from the SCF-Traces repository root after [installation](../README.md#installation).

## Generate one trajectory

This all-electron PBE calculation runs on CPU. The optional `--forces` flag adds the final Hellmann–Feynman forces.

```bash
scf-traces run examples/water.xyz --all-electron --device cpu --forces --output data/water.npz
```

## Read a trajectory

```python
from pathlib import Path
from scf_traces import load_trace

trace = load_trace(Path("data/water.npz"))
print(trace.metadata["converged"], trace.total_energy_ha)
print(trace.steps[0].band_energy_ha)
print(trace.gaussian.vks_moments.shape)
print(trace.gaussian.density_coefficients.shape)
print(trace.forces_ha_bohr)
```

The first step has two equal eigenvalue sums because the neutral molecule is spin restricted. The Gaussian arrays share the same axes for step, spin and basis function. At index `k`, `vks_moments[k]` describes the input potential and `density_coefficients[k]` describes its output spin density. The final density is fitted separately in `final_density_coefficients`.

## Compare two spin states

The [manifest](molecules.csv) pairs the neutral singlet with a doublet cation at the same geometry. Removing one beta electron gives `charge=1` and `spin=1`. The unrestricted calculation allows the two spin densities to differ.

```bash
scf-traces batch examples/molecules.csv --all-electron --device cpu --output-root data/ae
```

```python
from pathlib import Path
from scf_traces import load_trace

for name in ("water", "water_cation"):
    trace = load_trace(Path("data/ae") / f"{name}.npz")
    assert trace.metadata["converged"]
    print(name, trace.metadata["spin_electrons"], trace.steps[0].band_energy_ha)
```

The all-electron spin populations are $(5,5)$ for H₂O and $(5,4)$ for H₂O⁺. To run the same manifest with GTH pseudopotentials on a GPU, use a separate output directory.

```bash
scf-traces batch examples/molecules.csv --output-root data/gth
```

The GTH populations are $(4,4)$ and $(4,3)$ because the oxygen core is excluded. Keep both states of a geometry in the same dataset split. For an example with separate training and validation geometries, see [training NeuralPFT on water](https://github.com/dkhan42/neuralpft/blob/main/examples/README.md).
