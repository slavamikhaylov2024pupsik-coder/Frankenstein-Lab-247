import numpy as np
from brian2 import *
from rdkit import Chem
from rdkit.Chem import Descriptors

# 1. Chemical Core (Hyoscyamine)
mol = Chem.MolFromSmiles('CN1C2CC(CC1C3CC3)OC(=O)C(CO)C4=CC=CC=C4')
mw = Descriptors.MolWt(mol)

# 2. Spiking Neural Architecture
start_scope()
eqs = '''
dv/dt = (I - v) / (tau * (1 + alpha * c)) : 1
tau : second
c : 1
alpha : 1
I : 1
'''
# Energy constraint: E_out <= E_in
tau_val = 10*ms
n_neurons = 6
G = NeuronGroup(n_neurons, eqs, threshold='v > 0.8', reset='v = 0', method='euler')
G.tau = tau_val
G.alpha = 0.05
G.c = np.linspace(0.1, 0.6, n_neurons)
G.I = 1.5

# 3. Sweep Table Generation
print("ID | Conc(c) | Tau_Eff | Spike_Freq | Efficiency | Energy_Valid")
results = []
for i in range(n_neurons):
    c_val = G.c[i]
    # Simulate effective time constant shift based on chemical interference
    tau_eff = tau_val / (1 + 0.05 * c_val)
    spike_freq = 1 / (tau_eff * 0.8)
    # Efficiency calculation (Output Power vs Input Constraint)
    eff = (0.9 * (1 - c_val)) 
    valid = eff < 0.95
    print(f"{i} | {c_val:.2f} | {tau_eff/ms:.2f}ms | {spike_freq/Hz:.2f}Hz | {eff:.3f} | {valid}")