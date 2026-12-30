import numpy as np
from rdkit import Chem
from brian2 import *

# Molecular definitions: Mitragynine and Scopolamine
smiles_list = ["COC1=CC=C2C(=C1)C3CCN(C)C4C3C2=CC(=C4)C(=O)OC", "CN1C2CC3CC1CC(C3)(O2)C(=O)OC(CO)C4=CC=CC=C4"]
molecules = [Chem.MolFromSmiles(s) for s in smiles_list]

def energy_efficiency_sweep():
    # Efficiency must be < 95% due to entropy loss
    # E_out = E_in * efficiency
    e_in = np.linspace(100, 1000, 6)
    efficiency = 0.88
    e_out = e_in * efficiency
    
    print("In_Energy | Out_Energy | Loss | Status")
    for i in range(len(e_in)):
        loss = e_in[i] - e_out[i]
        print(f"{e_in[i]:7.1f} | {e_out[i]:9.1f} | {loss:4.1f} | ACTIVE")

# Spiking node simulation
start_scope()
eqs = '''
dv/dt = (I - v) / tau : 1
I : 1
tau : second
'''
G = NeuronGroup(2, eqs, threshold='v>1', reset='v=0', method='exact')
G.I = [0.5, 0.8]
G.tau = [10*ms, 20*ms]

energy_efficiency_sweep()
run(10*ms)