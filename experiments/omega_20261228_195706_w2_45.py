import numpy as np
from brian2 import *
from rdkit import Chem

# Disable Brian2 logging to prevent clutter
prefs.codegen.target = 'numpy'

def simulate_janus_interface(strain_values):
    e_0 = 1.2 
    alpha = -0.5 
    return e_0 + alpha * strain_values

def brian2_neuron_sim():
    # Reset Brian2 state for each iteration
    defaultclock.dt = 0.1*ms
    tau = 10*ms
    eqs = '''
    dv/dt = (-(v - ERest) + I_ext)/tau : volt
    ERest : volt
    I_ext : volt
    '''
    G = NeuronGroup(100, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='euler')
    G.ERest = -70*mV
    G.I_ext = 'rand()*20*mV'
    spikes = SpikeMonitor(G)
    run(100*ms, report=None)
    count = len(spikes.t)
    return count

strains = np.linspace(0.01, 0.05, 6)
bandgaps = simulate_janus_interface(strains)
spikes_count = []
for _ in range(6):
    spikes_count.append(brian2_neuron_sim())

efficiency = [(s / 100) * 0.92 for s in spikes_count]

header = f"{'Strain':<10} | {'BandGap':<10} | {'Spikes':<10} | {'Efficiency':<10}"
print(header)
print("-" * len(header))
for i in range(6):
    print(f"{strains[i]:<10.3f} | {bandgaps[i]:<10.3f} | {spikes_count[i]:<10} | {efficiency[i]:<10.4f}")

mol = Chem.MolFromSmiles("C=P") 
print(f"\nJanus_Core_SMILES: {Chem.MolToSmiles(mol)}")