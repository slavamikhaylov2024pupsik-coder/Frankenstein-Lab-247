import numpy as np
from scipy import integrate
import sympy as sp
from rdkit import Chem
from rdkit.Chem import Descriptors

# Physics of Bifurcation Efficiency (Scipy/Numpy/Sympy)
def bifurcation_efficiency(rate_loading):
    # Modeling stability transition under finite-rate loading, strictly < 95%
    critical_rate = 0.85
    efficiency = 0.94 - (np.abs(rate_loading - critical_rate) * 0.1)
    return max(0.0, min(0.94, efficiency))

rates = np.linspace(0.1, 1.0, 6)
efficiencies = [bifurcation_efficiency(r) for r in rates]
stabilities = [True if r > 0.5 else False for r in rates]
binding_capacities = [r * 15.4 for r in rates]

# Custom table printing (>= 5 rows)
header = f"{'Rate':<10} | {'Efficiency':<12} | {'Stability':<10} | {'Binding_Cap_mg':<16}"
separator = "-" * len(header)
print(header)
print(separator)
for r, eff, stab, bc in zip(rates, efficiencies, stabilities, binding_capacities):
    print(f"{r:<10.2f} | {eff:<12.3f} | {str(stab):<10} | {bc:<16.2f}")

# Molecular Structure (RDKit representation)
smiles_core = "O=C(O)c1ccc(C(=O)OCCC(=O)O)cc1"
mol = Chem.MolFromSmiles(smiles_core)
mw = Descriptors.MolWt(mol)
logp = Descriptors.MolLogP(mol)

print(f"\nCore Catalyst SMILES: {smiles_core}")
print(f"Molecular Weight: {mw:.2f} g/mol")
print(f"LogP: {logp:.2f}")