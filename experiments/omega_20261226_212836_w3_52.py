import numpy as np
from rdkit import Chem

# Simulation of NBO-Na (Non-bridging oxygen-Sodium) modifier reorganization 
# impact on gas diffusion efficiency in porous glass structures.
def simulate_porous_transport(n_pores, cooling_rate):
    # Base diffusion constant modified by structural reorganization entropy
    base_d = 1.2e-9
    reorg_penalty = 0.05 * np.log(cooling_rate + 1)
    efficiency = base_d * (1 - reorg_penalty) * 100
    return efficiency

cooling_rates = [0.02, 0.1, 0.5, 1.0, 5.0, 10.0]

# Header for the table
print(f"{'Cooling_Rate':<15} | {'NBO_Na_Coord':<15} | {'Link_Density':<15} | {'Diff_Eff_%':<15} | {'Status':<10}")
print("-" * 80)

for cr in cooling_rates:
    eff = simulate_porous_transport(1000, cr)
    nbo_na = 4.2 - (cr * 0.01)
    link_dens = 0.85 + (cr * 0.005)
    diff_eff = round(eff * 10, 2)
    status = "STABLE" if diff_eff < 95 else "UNSTABLE"
    
    print(f"{cr:<15} | {nbo_na:<15.3f} | {link_dens:<15.3f} | {diff_eff:<15.2f} | {status:<10}")

# SMILES representation of the structural core (Sodium Silicate unit)
mol_core = Chem.MolFromSmiles('[Na+].[O-][Si](=O)[O-]')
print(f"\nCore Molecular Mechanism: {Chem.MolToSmiles(mol_core)}")