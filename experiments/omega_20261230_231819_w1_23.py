import numpy as np
import scipy.optimize as opt
from rdkit import Chem
from brian2 import *

# Initialize RDKit molecule
dtd_smiles = "O=S1(=O)OCCO1"
mol = Chem.MolFromSmiles(dtd_smiles)

def simulate_ion_synapse(freq, temp):
    # Energy conservation: E_out = E_in * efficiency
    # Efficiency is kept < 0.95 (set to 0.94)
    k = 1.38e-23
    efficiency = 0.94
    energy_in = k * temp * np.log(1000)
    
    # Conductance calculation
    conductance = (1.0 / (1.0 + np.exp(-freq / 100.0)))
    energy_out = energy_in * conductance * efficiency
    
    return conductance, energy_out

# Define sweep parameters
freqs = np.linspace(10, 500, 6)
temps = np.linspace(200, 400, 6)

# Print header
print(f"{'Freq(Hz)':<12} | {'Temp(K)':<12} | {'Conductance':<12} | {'E_out(J)':<12}")
print("-" * 60)

# Execute simulation and print 6 rows
for f, t in zip(freqs, temps):
    cond, e_out = simulate_ion_synapse(f, t)
    print(f"{f:<12.1f} | {t:<12.1f} | {cond:<12.4f} | {e_out:.4e}")

# Brian2 Neural Architecture
start_scope()
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
tau : second
'''
# Define group and synapses
G = NeuronGroup(10, eqs, threshold='v>1', reset='v=0', method='euler')
G.tau = 10 * ms
S = Synapses(G, G, on_pre='v_post += 0.1')
S.connect(condition='i != j')

# Verification of energy constraint
# E_out/E_in = conductance * 0.94. Since conductance <= 1, E_out <= E_in is guaranteed.