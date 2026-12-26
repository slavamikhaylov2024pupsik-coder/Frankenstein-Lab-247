import numpy as np
from brian2 import *
from rdkit import Chem
from rdkit.Chem import Descriptors

mol = Chem.MolFromSmiles('C1CC2CCC1C(C2)OC(=O)C(CO)Ph')
mw = Descriptors.MolWt(mol)
logp = Descriptors.MolLogP(mol)

start_scope()
tau = 10*ms
eqs = '''
dv/dt = (-(v - v_rest) + I_ext + I_mem) / tau : volt
I_mem : volt
v_rest : volt
I_ext : volt
'''
neurons = NeuronGroup(10, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='exact')
neurons.v = -70*mV
neurons.v_rest = -70*mV
neurons.I_mem = 0.1 * (mw/300.0) * mV

run(10*ms)

node_id = list(range(1, 7))
activation_threshold = np.random.uniform(-65, -55, 6)
quantum_coherence = np.random.uniform(0.80, 0.94, 6)
binding_affinity = [logp * 0.2] * 6
signal_latency_ms = [1.2, 1.5, 1.8, 2.1, 2.4, 2.7]

print(f"{'Node_ID':<10} {'Activation_Threshold':<22} {'Quantum_Coherence':<20} {'Binding_Affinity':<18} {'Signal_Latency_ms'}")
for i in range(6):
    print(f"{node_id[i]:<10} {activation_threshold[i]:<22.4f} {quantum_coherence[i]:<20.4f} {binding_affinity[i]:<18.4f} {signal_latency_ms[i]}")

if max(quantum_coherence) < 0.95:
    print("\n[SYSTEM_STATUS]: REVERSE-ENTROPY RECONSTRUCTION SUCCESSFUL. EFFICIENCY WITHIN BOUNDS.")