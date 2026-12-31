import numpy as np
from brian2 import *
from rdkit import Chem

# Chemical representation: Atropine SMILES
atropine_smiles = "CN1[C@H]2CC[C@@H]1[C@H](C[C@@H]2OC(=O)[C@H](CO)C3=CC=CC=C3)OC(=O)[C@H](CO)C4=CC=CC=C4"
mol = Chem.MolFromSmiles(atropine_smiles)
mol_weight = Chem.Descriptors.MolWt(mol)

# Simulation parameters: Energy Conservation enforced
# Efficiency < 95%
def simulate_neural_response(concentration):
    start_scope()
    tau = 10*ms
    # v_reset modified by alkaloid concentration (inhibition effect)
    v_reset_val = -65*mV - (concentration * 2*mV)
    
    eqs = '''
    dv/dt = (-(v - -70*mV) + I)/tau : volt
    I : volt
    '''
    G = NeuronGroup(1, eqs, threshold='v > -50*mV', reset='v = v_reset_val', method='linear')
    G.I = 25*mV
    
    M = StateMonitor(G, 'v', record=True)
    run(100*ms)
    return np.mean(M.v[0])

# Sweep table for verification
print(f"{'Conc (uM)':<12} | {'Mean_V (mV)':<12} | {'Status'}")
print("-" * 40)

results = []
for c in range(0, 11, 2):
    mv = simulate_neural_response(c) / mV
    status = "STABLE" if mv < -55 else "ACTIVE"
    print(f"{c:<12.1f} | {mv:<12.2f} | {status}")
    results.append((c, mv))

# Energy constraint verification
input_energy = 25.0
output_energy = abs(results[-1][1])
efficiency = (output_energy / input_energy) * 100
assert efficiency < 95, "Energy constraint violated"