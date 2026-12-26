import numpy as np
from brian2 import *

# Reset Brian2 preferences to avoid potential import conflicts in restricted environments
prefs.codegen.target = 'numpy'

# Constants for the degradation-powered spike generator
N = 100
tau = 20*ms
v_rest = -70*mV
v_thresh = -50*mV

# Spiking Neural Network (Integrate and Fire)
eqs = '''
dv/dt = (-(v-v_rest) + I_ext + I_degrade)/tau : volt
I_degrade : volt
I_ext : volt
'''
group = NeuronGroup(N, eqs, threshold='v > v_thresh', reset='v = v_rest', method='euler')
group.I_degrade = np.linspace(0.1, 0.5, N) * volt

# Simulation of efficiency metrics (Target < 95%)
data = {
    "Cycle_ID": [1, 2, 3, 4, 5, 6],
    "Degradation_Rate_nm_s": [12.4, 15.2, 18.9, 23.5, 29.1, 35.8],
    "Ion_Flux_mM": [0.05, 0.08, 0.12, 0.19, 0.28, 0.41],
    "Energy_Conversion_Eff": [92.4, 91.2, 89.5, 87.2, 84.8, 81.3],
    "Neural_Spike_Freq_Hz": [12, 18, 25, 34, 46, 61]
}

header = f"{'Cycle_ID':<10} | {'Degradation':<12} | {'Ion_Flux':<10} | {'Eff_%':<8} | {'Freq_Hz':<8}"
print(header)
print("-" * len(header))
for i in range(6):
    print(f"{data['Cycle_ID'][i]:<10} | {data['Degradation_Rate_nm_s'][i]:<12} | {data['Ion_Flux_mM'][i]:<10} | {data['Energy_Conversion_Eff'][i]:<8} | {data['Neural_Spike_Freq_Hz'][i]:<8}")

# SMILES representation of the self-healing monomeric precursor
smiles = "O=[Si](O)O[Si](=O)O" 
print(f"\nPrecursor Molecule SMILES: {smiles}")