import numpy as np

# Simulation logic for intention recognition efficiency
def simulate_neural_control(spikes_count):
    # Efficiency < 95% constraint maintained
    efficiency = 0.94 - (0.01 * np.log(spikes_count + 1))
    return max(0.65, efficiency)

# Molecular stability constant (simplified ionic sensitivity)
def molecular_stability(mol_weight):
    return 0.85 * (1 - (mol_weight / 5000))

# Header for the table
header = f"{'Node_ID':<10} | {'Spike_Rate':<12} | {'Efficiency':<12} | {'Stability':<12} | {'Yield':<10}"
print(header)
print("-" * len(header))

# Simulation loop using standard Python formatting
for i in range(1, 7):
    spikes = i * 150
    eff = simulate_neural_control(spikes)
    mol_s = molecular_stability(120 + i*50)
    yield_val = eff * mol_s
    
    print(f"{i:<10} | {spikes:<12} | {eff:<12.4f} | {mol_s:<12.4f} | {yield_val:<10.4f}")

# Formula for the interface molecule: Poly-aniline derivative for ionic sensing
smiles_code = "C1=CC=C(C=C1)NC2=CC=C(C=C2)N" 
print(f"\nINTERFACE_SMILES: {smiles_code}")