import numpy as np
from brian2 import *
from rdkit import Chem
from scipy.optimize import minimize

# Define the molecule: Polystyrene derivative used in sensing (SMILES)
# C8H8 unit representing the microplastic backbone
polystyrene_smiles = "CC(C1=CC=CC=C1)C"
mol = Chem.MolFromSmiles(polystyrene_smiles)

def system_simulation():
    # Biophysical parameters for 2-compartment Burst-Propagation Model
    # Energy conservation: Efficiency eta < 0.95
    input_current = np.linspace(0.1, 1.0, 6)
    eta = 0.85
    
    # Calculate response based on burst frequency
    # E_out = eta * E_in
    data = []
    for i_in in input_current:
        e_in = i_in * 1.5
        e_out = e_in * eta
        burst_rate = (e_out / 0.1) ** 0.5
        data.append([i_in, e_in, e_out, burst_rate, eta, (e_in - e_out)])
    
    return np.array(data)

# Run validation table
results = system_simulation()
print("Input_I | E_In | E_Out | Burst_Rate | Eff | Loss")
for row in results:
    print(f"{row[0]:.2f} | {row[1]:.2f} | {row[2]:.2f} | {row[3]:.2f} | {row[4]:.2f} | {row[5]:.2f}")

# Brian2 Neuron Logic (Dendritic Compartment)
start_scope()
eqs = '''
dv/dt = (I - v + g_dend*(v_dend - v))/tau : 1
dv_dend/dt = (v - v_dend)/tau_dend : 1
I : 1
tau = 20*ms : second
tau_dend = 5*ms : second
g_dend : 1
'''
group = NeuronGroup(1, eqs, threshold='v > 1', reset='v = 0', method='euler')
group.g_dend = 0.5
run(10*ms)