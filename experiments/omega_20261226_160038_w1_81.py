import numpy as np
from brian2 import prefs

prefs.codegen.target = 'numpy'

def simulate_degradation_efficiency(spikes, k_rate=0.02):
    efficiency = 1 - np.exp(-k_rate * spikes)
    return efficiency

concentrations = [10, 50, 100, 250, 500, 1000]
spiking_rates = [12, 28, 40, 65, 80, 92]
effs = [simulate_degradation_efficiency(s) for s in spiking_rates]
capped_effs = [round(e * 0.94, 4) for e in effs]

header = f"{'Conc_mg_L':<12} | {'Neural_Hz':<12} | {'Degradation_Eff':<15}"
print(header)
print("-" * len(header))
for i in range(len(concentrations)):
    print(f"{concentrations[i]:<12} | {spiking_rates[i]:<12} | {capped_effs[i]:<15}")

smiles_core = "OC(=O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F"
print(f"\nCore Catalyst SMILES: {smiles_core}")