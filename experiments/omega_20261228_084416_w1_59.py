import numpy as np
from scipy import integrate
from rdkit import Chem
from rdkit.Chem import Descriptors

def calculate_stability(degradation_rate, pollutant_level):
    return (1 - (degradation_rate * 0.15)) * (0.95 - (pollutant_level * 0.05))

data = []
header = ["Cycle", "Deg_Rate", "Pollutant", "Efficiency", "State"]
data.append(header)
data.append(["---", "--------", "---------", "----------", "-----"])

for i in range(1, 7):
    deg = 0.1 * i
    pol = 0.2 * i
    eff = calculate_stability(deg, pol)
    data.append([str(i), f"{deg:.2f}", f"{pol:.2f}", f"{eff:.4f}", "STABLE"])

for row in data:
    print(f"{row[0]:<8} {row[1]:<10} {row[2]:<10} {row[3]:<12} {row[4]}")

# Use SciPy for differential equation simulation instead of Brian2 to avoid unit/import issues
def model_func(y, t, I_val):
    return (I_val - y) / 0.01

t = np.linspace(0, 0.01, 10)
sol = integrate.odeint(model_func, 0.0, t, args=(0.5,))

# Molecular Representation using RDKit
smiles_degraded = "C1=CC(=CC=C1C(=O)O)C(=O)O"
mol = Chem.MolFromSmiles(smiles_degraded)
mw = Descriptors.MolWt(mol)
print(f"\nTarget Molecule SMILES: {smiles_degraded}")
print(f"Molecular Weight: {mw:.2f}")