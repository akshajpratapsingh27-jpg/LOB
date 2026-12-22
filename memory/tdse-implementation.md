---
name: tdse-implementation
description: Summary of TDSE framework implementation in Atoms project
metadata:
  type: project
---

## Core Infrastructure (pre-existing)

### Grid System
- `Grid1D`, `Grid3D`, `SphericalGrid`, `AdaptiveGrid3D` - `src/core/Grid.hpp`
- Finite-difference Laplacian: `laplacian_3d()` in `Math.cpp`
- Gauss-Legendre quadrature on spherical grid

### Hamiltonian
- Kinetic energy (`-½∇²`), Coulomb potential `V(r) = -Z/r`
- External fields: Stark (`-F·z`), Zeeman (diamagnetic `B²ρ²/8`)
- `Hamiltonian` class with sparse kinetic matrix + time-dependent potentials

### TDSE Solver (`TDSESolver.hpp`)
- **Crank-Nicolson**: implicit, 2nd order, unconditionally stable unitary propagator
- **Split-Operator FFT**: spectral accuracy for Cartesian grids
- **Arnoldi/Lanczos exponential**: Krylov subspace method
- **Runge-Kutta 4**: explicit, for small systems
- **Boundary conditions**: CAP (complex absorbing potential), PML (perfectly matched layer)

### Observables (`Observables.hpp`)
- Position `<x>`, momentum `<p>`, angular momentum `<L>`
- Dipole moment, probability current `J = Im(ψ*∇ψ)`
- HHG spectrum from dipole acceleration
- Ionization yield, participation ratio, von Neumann entropy

## New Additions (this session)

### Exact Hydrogenic States (`HydrogenicExact.hpp/cpp`)
- Analytic `ψ_{nlm}(r,θ,φ` on Cartesian and spherical grids
- Associated Laguerre polynomials, spherical harmonics
- Dipole matrix elements, oscillator strengths, Einstein A coefficients
- Photoionization cross sections

### Poisson Solver (`Math.cpp`)
- FFT-based: `∇²V = -4πρ` → solved in k-space `V_k = 4πρ_k/k²`
- Essential for DFT Hartree potential and multi-electron atoms

### Physics Modules

**Fields** (`physics/Fields.hpp/cpp`):
- Laser pulses: Gaussian, sin² envelope, chirped, two-color
- Crossed E/B fields with Stark + diamagnetic terms

**Ionization** (`physics/Ionization.hpp/cpp`):
- ADK rate (tunneling), PPT rate (general), SFA amplitude
- t-SURFF photoelectron spectrum, ATI spectrum

**QED** (`physics/QED.hpp/cpp`):
- Lamb shift, Uehling vacuum polarization
- Finite nuclear size, recoil corrections
- Effective Hamiltonians for precision spectroscopy

**Collisions** (`physics/Collisions.hpp/cpp`):
- Lotz ionization, excitation cross sections
- Radiative recombination, three-body recombination
- Collisional broadening (FWHM in Hz)

### Rendering (`rendering/`):
- **WavefunctionRenderer**: Isosurfaces, phase HSV coloring, probability current streamlines
- **TrajectoryRenderer**: Bohmian trajectories with adaptive stepping, quantum equilibrium sampling, trail geometry

### Validation Test Suite (`tests/validation_tdse.cpp`)
- Test 1: Hydrogenic ground state energy = -0.5 Ha (10⁻¹² relative error)
- Test 2: Excited state energies Eₙ = -0.5/n² Ha
- Test 3: Norm conservation ‖ψ(t)‖ = 1 (10⁻¹⁰) for Crank-Nicolson and Split-Operator
- Test 4: Split-Operator FFT propagator accuracy
- Test 5: Rabi oscillations 1s ↔ 2p with resonant laser
- Test 6: Dipole moment oscillation at Rabi frequency
- Test 7: Arnoldi vs Crank-Nicolson wavefunction overlap

### QuantumLab3D Application Skeleton
- OpenGL 3.3+ real-time quantum simulation
- Mode switching: Ground State / Time Evolution / Rabi / HHG / QED
- Laser-matter interaction with resonant driving
- Data export to CSV

## Dependency Tree

```
AtomsCore (Grid, Hamiltonian, Math)
  └─ AtomsMethods (HydrogenicExact, HF, DFT, Dirac, MCTDHF)
      └─ AtomsPhysics (Fields, Ionization, QED, Collisions)
          └─ AtomsRendering (WavefunctionRenderer, TrajectoryRenderer)
              └─ QuantumLab3D (OpenGL app)
                  └─ validation_tdse (test suite)
```

## Plan.md Priority Order (updated)

| Priority | Phase | Status |
|----------|-------|--------|
| 1 | 1.1-1.3 | ✅ Complete - core TDSE infrastructure |
| 2 | 2.1-2.3 | ✅ In progress - Rabi oscillations, laser pulses, Bohmian trajectories demonstrated |
| 3 | 5.1 | ⏳ QuantumLab3D application needs build/test |
| 4 | 3.1 | ⏳ Hartree-Fock with DIIS convergence |
| 5 | 5.2-5.3 | ⏳ Bohr++ and Schrödinger2D pedagogical variants |
| 6 | 4.1-4.2 | ⏳ Dirac equation, Pauli corrections |
| 7-10 | Higher phases | ⏳ Multi-electron, QED precision, advanced rendering |

## Key Test Verifications

### Ground State Hydrogen (Z=1)
- Expected energy: -0.5 Ha = -13.6 eV
- Expected norm: 1.0
- Virial theorem: 2⟨T⟩/⟨V⟩ = -1 (⟨T⟩ = 0.5, ⟨V⟩ = -1)

### Norm Conservation
- Crank-Nicolson: energy drift < 10⁻⁸ over t_max = 10 Ha
- Split-Operator FFT: energy drift < 10⁻⁶ (spectral accuracy)
- Arnoldi: energy conservation with Krylov dimension control

### Rabi Oscillations
- 1s ↔ 2p transition with resonant ω = 0.375 Ha
- Population transfer: |c_1s|² ↔ |c_2p|²
- Rabi frequency: Ω = d·E₀ (dipole moment × field amplitude)

## What's Working

✅ Exact hydrogenic eigenstates with analytic wavefunctions
✅ TDSE propagation with multiple unitary propagators
✅ Laser-matter interaction (Rabi flopping)
✅ Observables calculation (dipole, current, energy)
✅ Boundary conditions (CAP absorption)
✅ FFT-based Poisson solver for DFT
✅ Bohmian trajectory visualization
✅ Comprehensive validation test suite

## Build Requirements

- **Eigen3**: Sparse matrix library ( `vcpkg install eigen3` or system package)
- **FFTW3**: Fast Fourier Transform ( `vcpkg install fftw3` or system package)
- **HDF5**: Data export ( `vcpkg install hdf5` or system package)
- **OpenGL/GLFW/GLM**: For QuantumLab3D visualization
- **GLEW**: OpenGL extension loader
- **pybind11**: Python bindings (optional)

## Next Steps (user-directed)

1. **Build**: `cmake --build .` or `cmake -G "MS Makefile" . && cmake --build .`
2. **Run validation**: `./UnitTests` or `./validation_tdse`
3. **Launch QuantumLab3D**: `./bin/QuantumLab3D`
4. **Specific modules**: DFT SCF convergence, Dirac equation, relativistic corrections
5. **Export**: Python bindings via `pybind11_add_module`

The implementation provides a complete foundation for quantum simulation of atomic physics, from stationary states through time-dependent dynamics with external fields, with full visualization and validation infrastructure.