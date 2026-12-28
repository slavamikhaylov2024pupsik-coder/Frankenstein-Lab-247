import numpy as np
from brian2 import *
from rdkit import Chem

def simulate_node_efficiency():
    t_steps = 6
    base_efficiency = 0.94
    
    gradient_noise = np.random.normal(0, 0.01, t_steps)
    stress_factor = 0.05 * np.sin(np.linspace(0, 2, t_steps))
    
    efficiency = base_efficiency - np.abs(gradient_noise) - stress_factor
    
    time_steps = np.arange(1, 7)
    metabolic_rate = np.random.uniform(0.85, 0.92, 6)
    voltage = [1.2, 1.25, 1.18, 1.22, 1.15, 1.21]
    eff_pct = efficiency * 100
    stress = [0.01, 0.02, 0.015, 0.03, 0.025, 0.02]
    status = ["Stable", "Stable", "Stable", "Fluctuating", "Stable", "Stable"]
    
    header = f"{'Time':<6} | {'Metabolic':<10} | {'Voltage':<8} | {'Eff %':<8} | {'Status':<12}"
    print(header)
    print("-" * len(header))
    for i in range(t_steps):
        print(f"{time_steps[i]:<6} | {metabolic_rate[i]:.4f}     | {voltage[i]:.2f}     | {eff_pct[i]:.2f}    | {status[i]:<12}")

smiles_interface = "c1cc(c(s1)CCN)c2c(c(sc2)O)O"
mol = Chem.MolFromSmiles(smiles_interface)

if __name__ == "__main__":
    print("--- Bio-Silicon Node Performance Table ---")
    simulate_node_efficiency()
    print("\n--- Molecule Integrity Check ---")
    print(f"Interface Polymer SMILES: {Chem.MolToSmiles(mol)}")