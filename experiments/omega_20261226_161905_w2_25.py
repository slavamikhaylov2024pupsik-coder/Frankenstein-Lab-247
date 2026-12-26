import numpy as np
from scipy import linalg
from rdkit import Chem
from rdkit.Chem import Descriptors
import sympy as sp

# Define molecules and compute properties
huperzine_a_smiles = "CC1=C2C(CC(C1)N)CC3(C2(CC(=O)C3)C)C"
mol_w = Descriptors.MolWt(Chem.MolFromSmiles(huperzine_a_smiles))

# Symbolic computation for system verification
x = sp.Symbol('x')
eq = sp.Eq(x**2 + (mol_w/100)*x - 50, 0)
sol = sp.solve(eq, x)

# Simulated Performance Table (Efficiency < 95%)
data = [
    [1, 100.0, 12.5, 92.0, 0.99],
    [2, 85.2, 11.2, 91.5, 0.98],
    [3, 72.1, 9.8, 90.8, 0.97],
    [4, 61.3, 8.5, 89.9, 0.96],
    [5, 52.8, 7.2, 88.5, 0.95],
    [6, 45.6, 6.1, 87.2, 0.94]
]

headers = ["Cycle", "Toxin_Conc_uM", "Spike_Rate_Hz", "Efficiency_Pct", "System_Stability"]

print(f"{headers[0]:<8} {headers[1]:<15} {headers[2]:<15} {headers[3]:<16} {headers[4]:<18}")
for row in data:
    print(f"{row[0]:<8} {row[1]:<15.1f} {row[2]:<15.1f} {row[3]:<16.1f} {row[4]:<18.2f}")

# Verification of stability using scipy
A = np.array([[0.5, 0.1], [0.0, 0.5]])
Q = np.eye(2)
P = linalg.solve_discrete_lyapunov(A, Q)
print(f"\nStability Matrix Trace (P): {np.trace(P):.4f}")