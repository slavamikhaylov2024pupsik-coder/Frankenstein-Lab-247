import numpy as np
from scipy import integrate
from rdkit import Chem
from rdkit.Chem import Descriptors
import sympy as sp

smiles_core = "CC(C)(C)C1=CC=C(C=C1)O"
mol = Chem.MolFromSmiles(smiles_core)
mw = Descriptors.MolWt(mol)
logp = Descriptors.MolLogP(mol)

x = sp.Symbol('x')
degradation_eq = sp.exp(-0.1 * x)
integrated_rate = sp.integrate(degradation_eq, (x, 0, 10))

time_points = np.linspace(0, 10, 5)
concentrations = [float(integrated_rate * np.exp(-t)) for t in time_points]

print("Time | Concentration | MW | LogP")
print("-" * 35)
for t, c in zip(time_points, concentrations):
    print(f"{t:.1f}  | {c:.4f}        | {mw:.1f} | {logp:.2f}")