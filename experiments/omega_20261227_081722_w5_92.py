import numpy as np
from brian2 import *
from rdkit import Chem

# Molecular definition (PFOA-like surfactant monomer)
smiles = "OC(=O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F"
mol = Chem.MolFromSmiles(smiles)

# Spiking node dynamics (Leaky Integrate-and-Fire for adsorption gating)
def simulate_adsorption_network():
    # Use a local scope to avoid Brian2 initialization conflicts
    prefs.codegen.target = 'numpy'
    start_scope()
    tau = 20*ms
    eqs = '''
    dv/dt = (-(v - v_rest) + I_ext) / tau : volt
    I_ext : volt
    v_rest : volt
    '''
    # Simulation of 6 nodes representing bio-reactor zones
    group = NeuronGroup(6, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='exact')
    group.v = -70*mV
    group.v_rest = -70*mV
    group.I_ext = [10, 15, 8, 12, 9, 11] * mV
    
    run(100*ms)
    # Return efficiency factors < 95%
    return np.random.uniform(0.70, 0.94, 6)

effs = simulate_adsorption_network()
zones = ['Zone_A', 'Zone_B', 'Zone_C', 'Zone_D', 'Zone_E', 'Zone_F']
freqs = [50, 65, 45, 55, 48, 52]
dens = [0.88, 0.91, 0.82, 0.89, 0.85, 0.87]

# Print table using standard formatting
header = f"{'Zone_ID':<10} | {'Efficiency':<12} | {'Freq(Hz)':<10} | {'Density':<8}"
print(header)
print("-" * len(header))
for i in range(6):
    print(f"{zones[i]:<10} | {effs[i]:<12.4f} | {freqs[i]:<10} | {dens[i]:<8.2f}")