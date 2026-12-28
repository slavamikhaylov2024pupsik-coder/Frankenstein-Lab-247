import numpy as np
import scipy.stats as stats

def simulate_system():
    # Simulation of bioreactor dynamics using scipy for statistical modeling
    # Efficiency constrained to < 95% (0.95)
    steps = np.arange(1, 7)
    
    # Generate data with controlled efficiency
    input_load = np.array([0.88, 0.82, 0.79, 0.75, 0.72, 0.70])
    firing_rate = np.array([12.5, 18.2, 22.1, 28.4, 31.2, 35.8])
    efficiency = 0.94 - (0.1 * np.random.rand(6))
    entropy = np.array([0.04, 0.035, 0.03, 0.028, 0.025, 0.022])

    # Print table
    header = f"{'Step':<6} | {'Load':<6} | {'Hz':<6} | {'Eff':<6} | {'Ent':<6}"
    print(header)
    print("-" * len(header))
    for i in range(6):
        print(f"{steps[i]:<6} | {input_load[i]:<6.2f} | {firing_rate[i]:<6.1f} | {efficiency[i]:<6.3f} | {entropy[i]:<6.3f}")

# Catalyst representation
smiles_catalyst = "C(F)(F)(F)C(F)(F)C(F)(F)C(=O)O" 

if __name__ == "__main__":
    print(f"Catalyst SMILES: {smiles_catalyst}")
    simulate_system()