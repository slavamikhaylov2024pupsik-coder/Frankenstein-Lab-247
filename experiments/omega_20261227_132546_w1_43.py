import numpy as np
from rdkit import Chem

# Model: Degradation-driven oscillation frequency (THz)
# Efficiency < 95% due to entropy increase in chemical etching
def simulate_degradation_system(steps=6):
    # SMILES for Boron-doped Diamond interface structure
    smiles = "B1C2C3C1C3C2" 
    mol = Chem.MolFromSmiles(smiles)
    
    header = f"{'Cycle':<8} | {'Degradation':<12} | {'Efficiency':<12} | {'Dispersion':<12} | {'Freq(THz)':<10}"
    print(header)
    print("-" * len(header))
    
    for i in range(steps):
        degradation_rate = (0.05 + (i * 0.02)) * 10
        efficiency = 92.0 - (i * 1.5)
        phase_shift = np.sin(i * 0.5) * 10.5
        thz_freq = 0.3 + (i * 0.01)
        
        print(f"{i+1:<8} | {round(degradation_rate, 2):<12} | {round(efficiency, 2):<12} | {round(phase_shift, 2):<12} | {round(thz_freq, 2):<10}")

def run_numpy_controller():
    t = np.linspace(0, 0.05, 500)
    v = -70 + 10 * np.sin(2 * np.pi * 10 * t)
    spikes = np.sum(v > -50)
    print(f"\nNeural Controller Simulation completed. Spikes detected: {spikes}")

simulate_degradation_system()
run_numpy_controller()