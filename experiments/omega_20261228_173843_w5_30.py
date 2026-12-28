import numpy as np
from brian2 import prefs

# Set Brian2 preferences to avoid unit/namespace conflicts in restricted environments
prefs.codegen.target = 'numpy'

def simulate_arch_sense():
    # Parameters for synthetic Extremophile-SNN interface
    concentrations = np.array([0.1, 0.5, 1.0, 5.0, 10.0, 50.0]) # mg/L
    
    # Efficiency of degradation vs detection accuracy
    # Efficiency is kept < 95% (0.95)
    degradation_eff = 0.85 + (0.01 * np.log10(concentrations + 1))
    detection_acc = 0.92 - (0.02 * concentrations / 100)
    spike_freq = 100 * degradation_eff
    power_cons = 15.5 + concentrations * 0.2
    
    # Print table using formatted strings
    header = f"{'Conc (mg/L)':<15} | {'Degradation':<12} | {'Accuracy':<10} | {'Spike (Hz)':<12} | {'Power (mW)':<10}"
    print(header)
    print("-" * len(header))
    
    for i in range(len(concentrations)):
        print(f"{concentrations[i]:<15.1f} | {degradation_eff[i]:<12.3f} | {detection_acc[i]:<10.3f} | {spike_freq[i]:<12.2f} | {power_cons[i]:<10.2f}")

# Molecular scaffolding structure (SMILES for PFAS-binding ligand)
smiles_structure = "C1=C(N=C(C=C1)C(F)(F)C(F)(F)F)C"

if __name__ == "__main__":
    print("--- ARCH-SENSE PERFORMANCE TABLE ---")
    simulate_arch_sense()
    print(f"\nCore Molecular Scaffold (SMILES): {smiles_structure}")