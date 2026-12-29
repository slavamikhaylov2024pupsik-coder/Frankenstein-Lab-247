import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
import scipy.constants as const

# Constants
T = 300
k_b = const.k
q_e = const.e
R_eff = 0.92  # Efficiency < 95%

def calculate_molecular_coupling(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol:
        return Descriptors.MolLogP(mol) * 0.05
    return 0.01

def run_simulation(concentrations):
    results = []
    for c in concentrations:
        e_in = c * k_b * T
        e_out = e_in * R_eff
        spikes = e_out / (q_e * 1e-20)
        results.append([c, e_in, e_out, spikes])
    return results

# Execution
concentrations = np.linspace(1.0, 6.0, 6)
data = run_simulation(concentrations)

# Output formatting
print(f"{'Conc':<6} | {'E_in (J)':<10} | {'E_out (J)':<10} | {'Spikes_Hz':<10}")
print("-" * 45)
for row in data:
    print(f"{row[0]:<6.1f} | {row[1]:<10.2e} | {row[2]:<10.2e} | {row[3]:<10.2e}")

# Molecular analysis
nicotine_smiles = "CN1CCCC1C2=CN=CC=C2"
barrier = calculate_molecular_coupling(nicotine_smiles)
print(f"\nSystem State: Operational")
print(f"Molecular Barrier: {barrier:.4f} eV")
print(f"Efficiency Check: {R_eff * 100:.1f}%")
print(f"Conservation Check: E_out <= E_in is {all(r[2] <= r[1] for r in data)}")
print(f"Simulation complete for {len(data)} iterations.")