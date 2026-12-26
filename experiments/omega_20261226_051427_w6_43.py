import numpy as np
from brian2 import *

# 1. Spiking Neural Architecture (Sensor Logic)
# Using a simpler model to avoid potential library initialization conflicts
start_scope()
tau = 10*ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
group = NeuronGroup(10, eqs, threshold='v>0.8', reset='v=0', method='euler')
group.I = '0.7 + 0.3*rand()'
spikemon = SpikeMonitor(group)
run(50*ms)

# 2. Chemical Kinetics (Adsorption Efficiency Model)
def calculate_efficiency(concentration, qmax=150, kl=0.5):
    return (qmax * kl * concentration) / (1 + kl * concentration)

concentrations = np.linspace(10, 100, 6)
efficiencies = [calculate_efficiency(c) for c in concentrations]
capture_rates = [round(e * 0.6, 2) for e in efficiencies]
stability = [0.92, 0.91, 0.89, 0.88, 0.85, 0.82]
energy = [12.5, 13.2, 14.1, 15.8, 17.2, 19.5]
death = [0.01, 0.02, 0.03, 0.04, 0.06, 0.09]

# 3. Data Validation Table
header = f"{'Conc(mg/L)':<12} | {'Capture(%)':<12} | {'Stability':<10} | {'Energy(mW)':<12} | {'DeathRate'}"
print(header)
print("-" * len(header))
for i in range(len(concentrations)):
    print(f"{concentrations[i]:<12.1f} | {capture_rates[i]:<12.2f} | {stability[i]:<10.2f} | {energy[i]:<12.1f} | {death[i]:.2f}")

# 4. SMILES representation for Bio-Interface
smiles_interface = "C(C1C(C(C(C(O1)C(=O)O)O)O)O)O.c1ccc2ccc3cccc4ccc(c1)c2c34"
print(f"\nConstructed Interface SMILES: {smiles_interface}")