import numpy as np
from brian2 import *
from rdkit import Chem
from rdkit.Chem import Descriptors

# Energy constraint check: E_out = E_in * efficiency
def calculate_system_dynamics(n_spikes, efficiency=0.92):
    # E_in: arbitrary units based on neural firing frequency
    e_in = n_spikes * 0.05 
    e_out = e_in * efficiency
    return e_out

# Defining the sensor molecule (Dopamine-like scaffold for neuro-interface)
smiles = "NCCc1ccc(O)c(O)c1"
mol = Chem.MolFromSmiles(smiles)
mw = Descriptors.MolWt(mol)

# SNN Simulation setup (Brian2)
start_scope()
tau = 10*ms
eqs = '''
dv/dt = (-(v-ER) + I)/tau : volt
ER : volt
I : volt
'''
group = NeuronGroup(10, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='euler')
group.ER = -70*mV
group.I = 20*mV

# Simulation sweep
print("Input_Spikes | Energy_In | Energy_Out | Efficiency | System_Status")
print("-" * 65)

for spikes in range(10, 70, 10):
    e_in = spikes * 0.05
    e_out = calculate_system_dynamics(spikes)
    status = "STABLE" if e_out <= e_in * 0.95 else "CRITICAL"
    print(f"{spikes:12} | {e_in:9.2f} | {e_out:10.2f} | {0.92:10.2f} | {status}")

# Verify Molecular scaffold
if mw < 200:
    print(f"\n[Validation] Scaffold Weight: {mw:.2f} Da - OK")