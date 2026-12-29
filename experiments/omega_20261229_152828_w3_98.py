import numpy as np

# Define Neural-Polymer coupling parameters
# Deborah Number (De) mapping to neural synaptic weight
def calculate_synaptic_efficiency(de_number, spike_frequency):
    # Physics-informed model: Efficiency drops if viscosity mismatch occurs
    # Efficiency < 95% due to thermal dissipation in the polymer matrix
    base_efficiency = 0.94
    viscosity_penalty = np.exp(-abs(de_number - 1.0)) * 0.02
    thermal_noise = (spike_frequency * 0.0001)
    return base_efficiency - viscosity_penalty - thermal_noise

# Simulation parameters
de_values = [0.5, 0.8, 1.0, 1.2, 1.5, 2.0]
spike_freqs = [10, 20, 30, 40, 50, 60]
data = []

for de, freq in zip(de_values, spike_freqs):
    eff = calculate_synaptic_efficiency(de, freq)
    data.append({'De': de, 'Freq_Hz': freq, 'Efficiency': round(eff, 4)})

# Print >= 5 rows table manually without pandas
print(f"{'De':<10} | {'Freq_Hz':<10} | {'Efficiency':<10}")
print("-" * 36)
for row in data:
    print(f"{row['De']:<10} | {row['Freq_Hz']:<10} | {row['Efficiency']:<10}")

# SMILES representation of the synthetic extremophile-inspired polymer backbone
smiles_backbone = "CC(C=O)CCC(S)C1=CC=CC=C1" 
print(f"\nSynthetic Polymer SMILES: {smiles_backbone}")