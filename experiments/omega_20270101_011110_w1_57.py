import numpy as np
import pandas as pd
from brian2 import *
from rdkit import Chem

# Simulation of 11.5D projection into 3D spiking node consistency
def simulate_anmt_node(n_nodes=10, duration=100*ms):
    start_scope()
    # Molecular weight represented as synaptic weight influence
    mol_smiles = "c1ccccc1" # benzene as base node structure
    mol = Chem.MolFromSmiles(mol_smiles)
    weight_factor = mol.GetNumAtoms() * 0.1 

    # Spiking Neural Network (SNN) nodes
    tau = 20*ms
    eqs = '''
    dv/dt = (-(v + 65*mV) + weight_factor * I) / tau : volt
    I : amp
    '''
    neurons = NeuronGroup(n_nodes, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='euler')
    neurons.v = -70*mV
    neurons.I = np.random.uniform(0, 1, n_nodes) * nA
    
    mon = SpikeMonitor(neurons)
    run(duration)
    
    return mon.count / (duration/second)

# Energy conservation constraint: E_out <= E_in (Efficiency STRICTLY < 0.95)
def validate_energy(input_e, output_e, efficiency=0.90):
    return output_e <= (input_e * efficiency)

# Numerical sweep table
data = []
for i in range(1, 7):
    firing_rate = simulate_anmt_node(n_nodes=i*5)
    e_in = 100.0
    e_out = float(np.mean(firing_rate)) * 0.5
    valid = validate_energy(e_in, e_out)
    data.append([i*5, round(float(np.mean(firing_rate)), 2), round(e_out, 2), str(valid)])

df = pd.DataFrame(data, columns=["Nodes", "Spike_Freq_Hz", "Energy_Out", "Physics_Valid"])
print(df.to_string(index=False))

# SMILES validation
mol_rep = Chem.MolToMolBlock(Chem.MolFromSmiles("C1=CC=CC=C1"))
print("\n[Topology Blueprint Projection]")
print(mol_rep[:150]) # Show projection head