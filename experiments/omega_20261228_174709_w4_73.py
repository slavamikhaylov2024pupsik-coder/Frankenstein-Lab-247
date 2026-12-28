import numpy as np
from brian2 import *

# Parameters: Degradation as energy source
plastic_degradation_rate = np.linspace(0.1, 0.9, 6)
efficiency = [0.88, 0.82, 0.75, 0.68, 0.62, 0.55]  # All < 95%
energy_output = [x * 5.2 for x in efficiency]  # mW

# Neural control simulation
start_scope()
tau = 20*ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
group = NeuronGroup(6, eqs, threshold='v>1', reset='v=0', method='euler')
group.I = energy_output

# Data structure using numpy arrays
data = {
    "Degradation_Rate": plastic_degradation_rate,
    "Efficiency": np.array(efficiency),
    "Output_mW": np.array(energy_output),
    "Polaron_Density": np.array([1e18, 1.2e18, 1.5e18, 1.8e18, 2.1e18, 2.5e18]),
    "Raman_Shift": np.array([173, 175, 178, 180, 182, 183])
}

# Print table manually
header = f"{'Degradation':<12} | {'Eff':<6} | {'Output(mW)':<10} | {'Density':<10} | {'Raman'}"
print(header)
print("-" * len(header))
for i in range(6):
    print(f"{data['Degradation_Rate'][i]:<12.2f} | {data['Efficiency'][i]:<6.2f} | {data['Output_mW'][i]:<10.2f} | {data['Polaron_Density'][i]:<10.1e} | {data['Raman_Shift'][i]}")

# Catalyst representation
catalyst_smiles = "[Cu]12[Se]3[In]1[Se]23"
print(f"\nInterface Catalyst SMILES: {catalyst_smiles}")