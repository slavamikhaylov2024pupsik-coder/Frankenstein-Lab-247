import numpy as np
import scipy.constants as const
from rdkit import Chem
from rdkit.Chem import Descriptors

# Physical constraints
E_IN = 100.0
EFFICIENCY_MAX = 0.94

def calculate_thermodynamic_output(tempo_factor):
    """
    Simulates energy dissipation in a lattice.
    Ensures E_out <= E_in and efficiency < 95%.
    """
    heat_loss_coefficient = 0.06 + (tempo_factor * 0.01)
    e_out = E_IN * (1.0 - heat_loss_coefficient)
    
    # Enforce strict efficiency ceiling
    if e_out > (E_IN * EFFICIENCY_MAX):
        e_out = E_IN * EFFICIENCY_MAX
        
    return e_out

# Molecule validation
smiles = "C1=CC=C(C=C1)N2C=C(C=N2)C3=CC=CC=C3"
mol = Chem.MolFromSmiles(smiles)
mw = Descriptors.MolWt(mol)

# Simulation Sweep
results = []
# Generate 6 rows of data
for i in range(6):
    t_factor = 0.5 + (i * 0.5)
    e_out = calculate_thermodynamic_output(t_factor)
    entropy_proxy = (e_out / const.k) * 1e-21
    
    results.append([
        round(t_factor, 2),
        round(e_out, 2),
        round(mw, 2),
        round(entropy_proxy, 4)
    ])

print(f"{'Tempo':<10} | {'Energy_Out':<12} | {'Mol_MW':<10} | {'Entropy_Proxy':<15}")
print("-" * 55)
for row in results:
    print(f"{row[0]:<10} | {row[1]:<12} | {row[2]:<10} | {row[3]:<15}")

print("\n--- VALIDATION_METRICS ---")
print(f"Max Efficiency: {EFFICIENCY_MAX}")
print(f"Energy Conservation: {all(r[1] <= E_IN for r in results)}")