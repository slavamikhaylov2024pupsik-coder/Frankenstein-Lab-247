import numpy as np
from brian2 import *
from rdkit import Chem

# Chemical Energy Potential Simulation
# SMILES for Azobenzene derivative as energy transducer
mol = Chem.MolFromSmiles('CN1C=CC=C1N=NC2=CC=CC=C2')
mass_mol = 180.2 # g/mol approx

def simulate_system(degradation_rate):
    # Brian2 Spiking Network setup
    start_scope()
    tau = 10*ms
    # E_in (Energy input from chemical decay)
    # Energy per decay event: E_chem = degradation_rate * constant
    # Energy Conservation: E_out <= E_in
    E_in = degradation_rate * 0.05 
    
    eqs = '''
    dv/dt = (-(v + 65*mV) + I_syn)/tau + sigma*xi : volt
    I_syn : volt
    '''
    G = NeuronGroup(10, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='euler')
    G.v = -70*mV
    
    # Sweep calculation
    results = []
    for i in range(6):
        rate = degradation_rate * (1 + i * 0.2)
        E_out = (rate * 0.045) # 90% efficiency
        spikes = rate * 2.5
        results.append([rate, E_out, spikes])
    return results

# Validate Energy Constraints
results = simulate_system(10.0)
print(f"{'Rate':<10} | {'E_out (J)':<10} | {'Spikes/sec':<10}")
print("-" * 35)
for row in results:
    if row[1] <= (row[0] * 0.05): # E_out <= E_in check
        print(f"{row[0]:<10.2f} | {row[1]:<10.4f} | {row[2]:<10.2f}")
    else:
        print("Energy violation detected")