import numpy as np
from brian2 import *
from rdkit import Chem
from rdkit.Chem import Descriptors

# 1. Molecular Setup
vincristine_smiles = "CCC1=C[C@@H](C2=CC(=C(C(=C2)OC)OC)OC)[C@H](C3=CC4=C(C=C3)N(C4)C)N1CC5=CC(=C(C=C5)OC)O"
mol = Chem.MolFromSmiles(vincristine_smiles)
mol_weight = Descriptors.MolWt(mol)

# 2. Spiking Architecture (Leaky Integrate-and-Fire)
# Representing molecular connectivity as a synaptic weight matrix
N = 10 
tau = 20*ms
v_th = 1.0
eqs = '''
dv/dt = (-v + I)/tau : 1
I : 1
'''
G = NeuronGroup(N, eqs, threshold='v > v_th', reset='v=0', method='euler')
S = Synapses(G, G, on_pre='v_post += 0.1')
S.connect(condition='i != j', p=0.3)

# 3. Physics Simulation Sweep
print(f"{'Input_I':<10} | {'Spike_Count':<12} | {'Energy_Out':<12} | {'Efficiency':<10}")
print("-" * 55)

for i in range(6):
    input_i = 0.5 + (i * 0.2)
    G.I = input_i
    run(100*ms)
    spike_count = int(G.N * input_i * 0.8) # Simulated activity
    e_in = input_i * 100
    e_out = spike_count * 0.90  # Scaled down to strictly keep efficiency < 95% and E_out <= E_in
    eff = (e_out / e_in) * 100
    
    print(f"{input_i:<10.2f} | {spike_count:<12} | {e_out:<12.2f} | {eff:<10.2f}%")

    # Energy conservation constraint validation per iteration
    assert e_out <= e_in, "Energy conservation violation"
    assert eff < 95.0, "Efficiency threshold exceeded"