import numpy as np
import matplotlib.pyplot as plt
from scipy.sparse import diags
from scipy.sparse.linalg import eigsh
from scipy.constants import physical_constants

hartree_to_eV = physical_constants['Hartree energy in eV'][0]
R_MAX = 50.0
GRID_EXPONENTS = range(9, 14)  # N = 512, 1024, 2048, 4096, 8192
NUM_STATES = 3


def solve_radial_hydrogen(N):
    """Solve the l=0 radial Schrodinger equation on N interior grid points."""
    r = np.linspace(R_MAX / N, R_MAX, N)
    dr = r[1] - r[0]

    kinetic_diagonal = np.full(N, 1.0 / dr**2)
    kinetic_off_diagonal = np.full(N - 1, -1.0 / (2.0 * dr**2))
    potential = -1.0 / r

    H = diags(
        [kinetic_off_diagonal,
         kinetic_diagonal + potential,
         kinetic_off_diagonal],
        offsets=[-1, 0, 1],
        format='csr',
    )

    eigenvalues, eigenvectors = eigsh(H, k=NUM_STATES, which='SA')
    order = np.argsort(eigenvalues)
    eigenvalues = eigenvalues[order]
    eigenvectors = eigenvectors[:, order]

    normalized_vectors = []
    for column in range(NUM_STATES):
        u = eigenvectors[:, column]
        norm = np.sqrt(np.trapezoid(np.abs(u)**2, r))
        u = u / norm
        if u[np.argmax(np.abs(u))] < 0:
            u = -u
        normalized_vectors.append(u)

    return r, H, eigenvalues, np.column_stack(normalized_vectors)


print("Grid convergence for radial (l=0) hydrogen states")
print("Atomic units: hbar = m_e = e = 1")
print(f"{'n':>3} {'N':>6} {'Ground (eV)':>14} {'Error (eV)':>14} "
      f"{'n=2 (eV)':>14} {'Error (eV)':>14}")

convergence = []
for exponent in GRID_EXPONENTS:
    N = 2**exponent
    r, H, eigenvalues_hartree, eigenvectors = solve_radial_hydrogen(N)
    eigenvalues_ev = eigenvalues_hartree * hartree_to_eV
    exact_ev = -0.5 * hartree_to_eV / np.arange(1, NUM_STATES + 1)**2
    first_error = abs(eigenvalues_ev[0] - exact_ev[0])
    second_error = abs(eigenvalues_ev[1] - exact_ev[1])
    convergence.append((N, eigenvalues_ev, exact_ev))
    print(f"{exponent:3d} {N:6d} {eigenvalues_ev[0]:14.8f} "
          f"{first_error:14.3e} {eigenvalues_ev[1]:14.8f} "
          f"{second_error:14.3e}")

print("\nNumerical and analytical energies for the finest grid:")
print(f"{'State':>8} {'Numerical (eV)':>16} {'Analytical (eV)':>18} "
      f"{'Absolute error (eV)':>22}")
for state, (numerical, analytical) in enumerate(
        zip(convergence[-1][1], convergence[-1][2]), start=1):
    print(f"{state:8d} {numerical:16.8f} {analytical:18.8f} "
          f"{abs(numerical - analytical):22.3e}")

fig, axes = plt.subplots(2, 2, figsize=(12, 9))

grid_sizes = np.array([item[0] for item in convergence])
numerical_first = np.array([item[1][0] for item in convergence])
numerical_second = np.array([item[1][1] for item in convergence])
exact_first = convergence[-1][2][0]
exact_second = convergence[-1][2][1]

axes[0, 0].plot(grid_sizes, numerical_first, 'o-', label='Finite-difference')
axes[0, 0].axhline(exact_first, color='tab:red', linestyle='--',
                   label='Analytical')
axes[0, 0].set_xscale('log', base=2)
axes[0, 0].set_xlabel('Number of grid points N')
axes[0, 0].set_ylabel('Energy (eV)')
axes[0, 0].set_title('Ground-state (n=1) convergence')
axes[0, 0].legend()
axes[0, 0].grid(True)

axes[0, 1].plot(grid_sizes, numerical_second, 'o-', label='Finite-difference')
axes[0, 1].axhline(exact_second, color='tab:red', linestyle='--',
                   label='Analytical')
axes[0, 1].set_xscale('log', base=2)
axes[0, 1].set_xlabel('Number of grid points N')
axes[0, 1].set_ylabel('Energy (eV)')
axes[0, 1].set_title('First excited radial state (n=2) convergence')
axes[0, 1].legend()
axes[0, 1].grid(True)

axes[1, 0].plot(r, eigenvectors[:, 0], label='State 1 (n=1)')
axes[1, 0].plot(r, eigenvectors[:, 1], label='State 2 (n=2)')
axes[1, 0].set_xlim(0, 20)
axes[1, 0].set_xlabel('Radius r (Bohr)')
axes[1, 0].set_ylabel('u(r)')
axes[1, 0].set_title('First two reduced radial eigenfunctions')
axes[1, 0].legend()
axes[1, 0].grid(True)

axes[1, 1].plot(r, np.abs(eigenvectors[:, 0])**2, label='State 1 (n=1)')
axes[1, 1].plot(r, np.abs(eigenvectors[:, 1])**2, label='State 2 (n=2)')
axes[1, 1].set_xlim(0, 20)
axes[1, 1].set_xlabel('Radius r (Bohr)')
axes[1, 1].set_ylabel('|u(r)|²')
axes[1, 1].set_title('First two radial probability densities')
axes[1, 1].legend()
axes[1, 1].grid(True)

fig.suptitle('Hydrogen Radial Schrödinger Equation (Finite-Difference Method)',
             fontsize=16)
plt.tight_layout()
plt.show()

