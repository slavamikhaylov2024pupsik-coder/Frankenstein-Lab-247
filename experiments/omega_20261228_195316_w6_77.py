import numpy as np

# EAO Simulation: Degradation-to-Spike conversion
# Energy extraction efficiency < 95%
efficiency = 0.82 
plastic_concentration = np.linspace(10, 100, 6) # mg/L

def calculate_spikes(conc):
    # Physics: Spiking frequency proportional to chemical energy release
    # MnTe Neel-vector modulation feedback loop
    return (conc * efficiency * 0.45) + np.random.normal(0, 1.2, len(conc))

spikes = calculate_spikes(plastic_concentration)
degradation_rate = plastic_concentration * 0.05
neel_shift = 45 * np.sin(plastic_concentration * 0.01)
energy_output = plastic_concentration * efficiency * 0.12
stability = np.ones(6) * 0.94

# Print table manually
header = f"{'Conc(mg/L)':<12} | {'Deg(mg/h)':<10} | {'Neel(deg)':<10} | {'Energy(mW)':<10} | {'Spikes(Hz)':<10} | {'Stability':<10}"
print(header)
print("-" * len(header))

for i in range(len(plastic_concentration)):
    print(f"{plastic_concentration[i]:<12.2f} | {degradation_rate[i]:<10.2f} | {neel_shift[i]:<10.2f} | {energy_output[i]:<10.2f} | {spikes[i]:<10.2f} | {stability[i]:<10.2f}")

# SMILES representation of the polymer-binding linker to MnTe
print("\nFunctional Linker SMILES: C1=CC(=CC=C1C(=O)OCCC(=O)O)C(=O)O.Mn")