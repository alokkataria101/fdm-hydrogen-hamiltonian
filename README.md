# Hydrogen Radial Schrödinger Equation with Finite Differences

This project numerically solves the radial, s-state (l = 0) Schrödinger
equation for the hydrogen atom using the finite-difference method (FDM).
It reports the first three eigenvalues in electronvolts, studies convergence
as the grid is refined through powers of two, and plots the first two
normalized radial eigenfunctions and probability densities.

This implementation is **not** a general three-dimensional hydrogen or
linear-algebra solver. It solves only the radial equation after separation
of variables.

## Physical equation

In atomic units (`hbar = m_e = e = 1`), the reduced radial equation is

```text
[-1/2 d²/dr² - 1/r] u(r) = E u(r)
```

with boundary conditions `u(0) = 0` and `u(r_max) = 0`. The reduced radial
function is `u(r) = r R(r)`, where `R(r)` is the ordinary radial function.
The density `|u(r)|²` is the radial probability density used in this program.

The analytical s-state energies are

```text
E_n = -0.5 / n² Hartree = -13.605693122994 / n² eV
```

## Finite-difference Hamiltonian

The number of interior grid points is `N = 2^n`, with values selected from
512 through 8192. The maximum radius is `r_max = 50` Bohr. The grid starts at
`dr` and ends at `r_max`, so `u(0)` is imposed as a Dirichlet boundary
condition.

For a uniform grid spacing `dr`, the second derivative is approximated by

```text
d²u/dr² ≈ (u[i-1] - 2u[i] + u[i+1]) / dr²
```

Therefore the Hamiltonian is symmetric tridiagonal. Its matrix elements are:

```text
H[i,i]   = 1/dr² - 1/r_i
H[i,i-1] = -1/(2 dr²)
H[i,i+1] = -1/(2 dr²)
```

All other entries are zero. Because the off-diagonal entries are identical
and real, `H[i,j] = H[j,i]`, so the Hamiltonian is Hermitian (real symmetric).

This is the key finite-difference matrix represented with SciPy's sparse
tridiagonal format. Only the lowest eigenpairs are calculated with
`scipy.sparse.linalg.eigsh`.

## Setup

Run all commands from the repository root.

### macOS and Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python hydrogen_radial_schrodinger_fdm.py
```

### Windows PowerShell

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python hydrogen_radial_schrodinger_fdm.py
```

When finished, deactivate the environment:

```bash
deactivate
```

## Output

The terminal output contains:

- a convergence table for `N = 2^n`;
- the ground-state and first-excited-state errors;
- numerical and analytical values in eV for the first three states on the
  finest grid.

The figures show:

- ground-state energy convergence;
- first-excited-state energy convergence;
- `u(r)` for only the first two eigenstates;
- `|u(r)|²` for only the first two eigenstates.