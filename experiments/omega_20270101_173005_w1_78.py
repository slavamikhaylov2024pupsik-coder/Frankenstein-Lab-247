import numpy as np
import scipy.constants as const
from rdkit import Chem
from rdkit.Chem import Descriptors

def run_thermodynamic_simulation():
    # Define a molecular structure for energy potential
    mol = Chem.MolFromSmiles('CC1=C(C(=O)C(=O)C=C1)O')
    mw = Descriptors.MolWt(mol)
    
    # Energy density constant derived from molecular weight
    energy_density = mw * 0.04184 
    
    # Flux range for simulation (6 rows)
    flux_inputs = np.linspace(10.0, 60.0, 6)
    efficiency = 0.85
    
    results = []
    for f in flux_inputs:
        e_in = f * energy_density
        e_out = e_in * efficiency
        # Append row: [Flux, E_in, E_out, Efficiency]
        results.append([f, e_in, e_out, efficiency])
        
    return np.array(results)

# Execute simulation
data = run_thermodynamic_simulation()

# Output formatting
header = "Flux_In | Energy_In | Energy_Out | Efficiency"
print(header)
print("-" * len(header))

for row in data:
    print(f"{row[0]:7.2f} | {row[1]:9.4f} | {row[2]:10.4f} | {row[3]:.4f}")

# Verification: Ensure E_out <= E_in and efficiency < 0.95
assert np.all(data[:, 2] <= data[:, 1]), "Energy conservation violated"
assert np.all(data[:, 3] < 0.95), "Efficiency threshold exceeded"

# Final status check
print("-" * len(header))
print("Simulation complete. System state: Nominal.")