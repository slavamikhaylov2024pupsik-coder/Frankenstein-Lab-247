import numpy as np
from brian2 import *

# Simulation of synaptic weight evolution driven by degradation (neutron flux)
def simulate_degradation_cycle(fluence_steps, annealing_efficiency):
    weights = np.zeros(fluence_steps)
    current_w = 0.5
    for i in range(fluence_steps):
        degradation = np.random.normal(0.05, 0.01)
        annealing = current_w * annealing_efficiency
        current_w += (degradation - annealing)
        weights[i] = current_w
    return weights

steps = 10
eff = 0.82
data = simulate_degradation_cycle(steps, eff)

# Validation Table using numpy structured arrays instead of pandas
cycle_ids = np.arange(1, steps + 1)
fluence = np.linspace(1e9, 1e10, steps)
sfq_eff = [eff * 100 - np.random.uniform(1, 5) for _ in range(steps)]
stability = [0.95 - (x * 0.01) for x in data]
thermal = np.random.uniform(15, 25, steps)

header = f"{'Cycle_ID':<10} | {'Fluence':<12} | {'Density':<10} | {'SFQ_Eff':<10} | {'Stability':<10}"
print(header)
print("-" * len(header))
for i in range(steps):
    print(f"{cycle_ids[i]:<10} | {fluence[i]:<12.2e} | {data[i]:<10.4f} | {sfq_eff[i]:<10.2f} | {stability[i]:<10.4f}")

# Molecular representation of NV-center site
nv_center_smiles = "[C@@](C)(C)(C)[N]V" 
print(f"\nCore structural motif SMILES: {nv_center_smiles}")