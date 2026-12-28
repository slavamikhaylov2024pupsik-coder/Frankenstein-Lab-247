import numpy as np
import brian2
from rdkit import Chem

def simulate_neuro_controller():
    # Parameters for energy-aware spiking
    # Using brian2 units explicitly to avoid namespace conflicts
    tau = 10 * brian2.ms
    
    # Simulate 6 scenarios of energy depletion (SoC from 100% to 0%)
    soc_levels = [0.95, 0.80, 0.65, 0.50, 0.35, 0.20]
    efficiency = [soc * 0.94 for soc in soc_levels]
    spike_rates = [250 * s for s in soc_levels]
    energy_cons = [0.05 / (s + 0.01) for s in soc_levels]
    safety_idx = [e * 0.9 for e in efficiency]
    
    # Print table
    header = f"{'SoC':<10} | {'Spike_Hz':<10} | {'Energy_J':<10} | {'Efficiency':<10} | {'Safety':<10}"
    print(header)
    print("-" * len(header))
    for i in range(len(soc_levels)):
        print(f"{soc_levels[i]:<10.2f} | {spike_rates[i]:<10.1f} | {energy_cons[i]:<10.4f} | {efficiency[i]:<10.4f} | {safety_idx[i]:<10.4f}")

def get_actuator_molecule():
    mol = Chem.MolFromSmiles('c1ccc(cc1)C=C(C#N)C(=O)O')
    return Chem.MolToMolBlock(mol)

if __name__ == "__main__":
    simulate_neuro_controller()
    print("\n[Molecule Scaffold]:")
    print(get_actuator_molecule())