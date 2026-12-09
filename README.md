# Hubbard VMC

### Stripes or superconducting pairing? Exploring competing quantum states on finite Hubbard lattices.

When electrons strongly repel each other, their collective behavior can be surprisingly difficult to predict. This project builds a numerical laboratory for the doped Hubbard model, comparing stripe and uniform d-wave pairing candidates with variational Monte Carlo (VMC), stochastic reconfiguration (SR), and small-lattice exact diagonalization.

[中文介绍](README.zh-CN.md) · [Research report](REPORT.md) · [Figures](figures/) · [Data & reproduction](docs/DATA.md)

## Main finding

For a 16×4 cylinder at U/t = 8, t′ = 0 and hole doping 1/8, three initial candidates were optimized for 1,600 updates each. The period-8 stripe candidate reached the lowest measured endpoint energy among the tested states.

| Initial candidate | Energy per site (t), mean ± sampling SE |
| --- | ---: |
| **Period-8 stripe** | **−0.69049 ± 0.00038** |
| Uniform d-wave | −0.68411 ± 0.00039 |
| Period-4 stripe | −0.66947 ± 0.00044 |

![Competing charge, spin and pairing orders](figures/04_competing_orders.png)

## From exact solutions to larger lattices

- **3×4:** exact diagonalization of 627,264 configurations at hole doping 1/6 provides a small-system reference.
- **8×4 and 16×4:** increasingly expressive variational wavefunctions enable comparisons beyond the small exact benchmark.
- **Optimization and uncertainty:** multi-chain sampling, frozen endpoint measurements, and Lanczos checks separate statistical uncertainty from limitations of the variational approach.

![Zero-variance extrapolation comparison](figures/02_zero_variance.png)

A second important finding is that zero-variance extrapolation can depend strongly on the path used to generate trial states. A deceptively precise fit need not be a reliable ground-state estimate.

## Reproduce the small-system benchmark

```sh
python -m venv .venv
# Activate it: . .venv/bin/activate (Linux/macOS) or .venv\Scripts\Activate.ps1 (PowerShell).
python -m pip install -r requirements.txt
python -m unittest discover -v
python exact.py --output ed-reproduction
python engine.py --help
```

The archived preparation run passed 31 unit tests and checked 13 frozen endpoint parameter sets and four figures, using Python 3.13.5, NumPy 2.3.5 and SciPy 1.17.0. The complete 1,600-update optimizations were not independently repeated in that preparation run.

| Explore | Contents |
| --- | --- |
| [Research report](REPORT.md) | Scientific questions, methods and numerical results |
| [Exact diagonalization](exact.py) | Sparse-Hamiltonian Lanczos reference |
| [Wavefunctions](wave.py) | Slater/AGP, Jastrow and RBM trial states |
| [VMC engine](engine.py) | Sampling and stochastic reconfiguration |
| [Observables](observables.py) | Charge, spin and pairing measurements |
| [Data availability](docs/DATA.md) | Included summary data and requirements for full trajectory reproduction |

## Scientific scope

The large-lattice result is a comparison of finite-system variational endpoints, not a proof of the two-dimensional ground state or superconducting long-range order. Sampling errors do not include ansatz, optimization or finite-size biases; some endpoints retain descent directions. The exact benchmark uses a different filling, and width scaling is needed for a two-dimensional conclusion.

Related work: [PRB 98, 205132](https://doi.org/10.1103/PhysRevB.98.205132) · [PRResearch 4, 013239](https://doi.org/10.1103/PhysRevResearch.4.013239).

This computational research showcase includes source code, tests, figures and numerical summaries. Full production arrays and logs are held privately. The public small-system benchmark runs with the files in this repository.

Maintainer: `prooflog553`. See [research, AI assistance and reuse notes](NOTICE.md).
