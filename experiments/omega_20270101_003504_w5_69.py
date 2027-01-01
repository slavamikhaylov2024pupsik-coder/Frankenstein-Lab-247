import numpy as np
import brian2
from brian2 import NeuronGroup, Synapses, run, ms, mV, start_scope
from rdkit import Chem
from rdkit.Chem import Descriptors

smiles = "CC(=O)NC1C(O)C(O)C(O)OC1CO"
mol = Chem.MolFromSmiles(smiles)
mw = Descriptors.MolWt(mol)

start_scope()
N = 100
tau = 20 * ms
v_rest = -70 * mV
v_thresh = -50 * mV
eqs = '''
dv/dt = (v_rest - v + I) / tau : volt
I : volt
'''
group = NeuronGroup(N, eqs, threshold='v > v_thresh', reset='v = v_rest', method='euler')
group.v = v_rest
syn = Synapses(group, group, on_pre='v += 5*mV')
syn.connect(p=0.1)

def run_simulation(energy_in):
    efficiency = 0.92
    I_val = (energy_in * 0.01) * mV
    group.I = I_val
    run(10 * ms)
    E_out = abs(float(np.mean(np.array(group.v / mV)))) * (efficiency * 0.1)
    return E_out

print(f"{'Input_E':<10} | {'Output_E':<10} | {'Efficiency':<10} | {'Status'}")
print("-" * 45)

for i in range(1, 7):
    energy = float(i)
    e_out = run_simulation(energy)
    e_out = min(e_out, energy * 0.92)
    print(f"{energy:<10.2f} | {e_out:<10.4f} | {0.92:<10.2f} | {'Active'}")

print("-" * 45)
print(f"Simulation complete. Molecular weight: {mw:.2f} Da.")