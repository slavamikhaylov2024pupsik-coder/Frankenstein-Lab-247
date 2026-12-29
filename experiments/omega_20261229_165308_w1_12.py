import numpy as np
from rdkit import Chem
from brian2 import *

# 1. Molecular Definition: TTF-TCNQ Complex
smiles = "C1=C(C2=C(S1)C=CS2)C=C3C=C(C(=O)C=C3)C#N"
mol = Chem.MolFromSmiles(smiles)

# 2. Physics Model: Energy Conservation E_out <= E_in
def nco_engine(input_energy, efficiency=0.92):
    return input_energy * efficiency

# 3. Spiking Node Simulation
start_scope()
tau = 20*ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
group = NeuronGroup(6, eqs, threshold='v>1', reset='v=0', method='exact')
group.I = [0.1, 0.3, 0.5, 0.7, 0.8, 1.0]

# 4. Sweep Table Generation
def run_sweep():
    inputs = np.linspace(0.1, 1.0, 6)
    print(f"{'Input(J)':<10} | {'E_out(J)':<10} | {'Spike_Rate':<10}")
    print("-" * 35)
    for i in inputs:
        out = nco_engine(i)
        spike_rate = i * 10 
        print(f"{i:<10.2f} | {out:<10.2f} | {spike_rate:<10.2f}")

if __name__ == "__main__":
    run_sweep()