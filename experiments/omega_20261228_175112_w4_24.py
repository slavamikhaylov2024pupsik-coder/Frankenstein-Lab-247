import numpy as np
from brian2 import prefs

# Set Brian2 preferences to avoid initialization issues in restricted environments
prefs.codegen.target = 'numpy'

def simulate_actuator_cycle(steps=100):
    np.random.seed(42)
    
    # Physics parameters
    degradation_rate = np.random.uniform(0.01, 0.05, steps)
    energy_harvested = np.zeros(steps)
    efficiency = np.zeros(steps)
    entropy = np.zeros(steps)
    
    for i in range(steps):
        # Efficiency < 95% due to entropy production
        eff = 0.94 - (degradation_rate[i] * 5)
        energy_harvested[i] = 100 * eff
        efficiency[i] = eff * 100
        entropy[i] = (1 - eff) * 100
        
    # Manual table formatting
    header = f"{'Cycle':<10} | {'Degradation':<12} | {'Energy(mJ)':<12} | {'Eff(%)':<8} | {'Entropy(%)':<10}"
    print(header)
    print("-" * len(header))
    
    for i in range(6):
        print(f"{i+1:<10} | {degradation_rate[i]:<12.4f} | {energy_harvested[i]:<12.2f} | {efficiency[i]:<8.2f} | {entropy[i]:<10.2f}")

if __name__ == "__main__":
    simulate_actuator_cycle()
    print("\nFunctional Monomer SMILES:")
    print("CC(C(=O)NCC(C)C)C.SSc1ccccc1")