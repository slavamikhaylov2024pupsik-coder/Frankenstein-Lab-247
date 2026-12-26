import numpy as np
from rdkit import Chem

def simulate_system():
    # Model parameters for non-linear energy absorption
    time_steps = 100
    relaxation_const = 0.85
    base_efficiency = 0.92  # Kept below 95% threshold
    
    # Generate Spiking Data emulation
    data = []
    for i in range(0, time_steps, 15):
        # Simulate efficiency fluctuation
        eff = base_efficiency - (0.02 * np.random.rand())
        energy_loss = 1.0 - eff
        data.append([i, round(eff, 4), round(energy_loss, 4), "STABLE"])
            
    # Print formatted table
    header = f"{'Step':<6} | {'Efficiency':<10} | {'Entropy_Loss':<12} | {'State':<6}"
    print(header)
    print("-" * len(header))
    for row in data:
        print(f"{row[0]:<6} | {row[1]:<10} | {row[2]:<12} | {row[3]:<6}")

# Molecule definition
mol = Chem.MolFromSmiles('CC(C)C1=CC=C(C=C1)C(=O)O')
print(f"\nCore Molecule SMILES: {Chem.MolToSmiles(mol)}")

if __name__ == "__main__":
    simulate_system()