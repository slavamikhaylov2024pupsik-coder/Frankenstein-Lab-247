import numpy as np
from rdkit import Chem

# Define the degradation-power cycle parameters
degradation_rate = 0.08
recovery_efficiency = 0.92

def simulate_cycle(steps):
    cycles = np.arange(1, steps + 1)
    rigidity = np.zeros(steps)
    flux = np.zeros(steps)
    status = []
    
    current_state = 1.0
    for i in range(steps):
        current_state -= degradation_rate
        energy_release = (1.0 - current_state) * 0.85
        current_state += energy_release
        
        rigidity[i] = round(current_state, 4)
        flux[i] = round(energy_release * 100, 2)
        status.append("Stable" if current_state > 0.5 else "Critical")
        
    return cycles, rigidity, flux, status

# Run simulation
steps = 6
cycles, rigidity, flux, status = simulate_cycle(steps)

# Print table using standard formatting
print(f"{'Cycle':<8} | {'Rigidity':<10} | {'Flux':<8} | {'Status':<10}")
print("-" * 45)
for i in range(steps):
    print(f"{cycles[i]:<8} | {rigidity[i]:<10} | {flux[i]:<8} | {status[i]:<10}")

# RDKit validation of the core active molecule
smiles_core = "[Mo](Se)(Se).C1=CC=C(C=C1)C=C"
mol = Chem.MolFromSmiles(smiles_core)
if mol:
    print(f"\nMolecular Scaffold Validated: {Chem.MolToSmiles(mol)}")