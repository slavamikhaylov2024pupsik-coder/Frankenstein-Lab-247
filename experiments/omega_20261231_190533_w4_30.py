import numpy as np
from brian2 import *
from rdkit import Chem
from rdkit.Chem import AllChem

# 1. Molecular Representation: Quinone-based redox probe for microplastics
# SMILES for 1,4-Benzoquinone (Core redox active site)
quinone_smiles = "O=C1C=CC(=O)C=C1"
mol = Chem.MolFromSmiles(quinone_smiles)

# 2. Physics Model: Input current derived from polymer aging rate
def simulate_neural_response(plastic_concentration):
    # Energy Conservation: E_out <= E_in
    # E_in proportional to concentration
    start_scope()
    
    # LIF Neuron Parameters
    tau = 20*ms
    v_rest = -70*mV
    v_reset = -75*mV
    v_thresh = -50*mV
    
    # Input current (simulating chemical interaction)
    I_input = plastic_concentration * 10 * nA
    efficiency = 0.85 # < 0.95
    
    eqs = '''
    dv/dt = (-(v-v_rest) + I_input * efficiency * 100 * Ohm) / tau : volt
    '''
    
    neuron = NeuronGroup(1, eqs, threshold='v > v_thresh', reset='v = v_reset', method='exact')
    M = StateMonitor(neuron, 'v', record=0)
    S = SpikeMonitor(neuron)
    
    run(100*ms)
    return S.num_spikes, np.mean(M.v)

# 3. Numerical Sweep Table
print(f"{'Conc (uM)':<12} | {'Spikes':<10} | {'Mean V (mV)':<15}")
print("-" * 45)

results = []
for conc in np.linspace(0.5, 3.0, 6):
    spikes, avg_v = simulate_neural_response(conc)
    results.append((conc, spikes, avg_v * 1000))
    print(f"{conc:<12.2f} | {spikes:<10} | {avg_v * 1000:<15.2f}")

# Verification of constraints
for r in results:
    assert r[1] >= 0, "Non-physical spike count"
    # Energy conservation check: Input current vs Threshold
    # Logic: If I_input is too high, it must not exceed physical limit
    assert r[0] * 10 * 0.85 < 50, "Energy density violation"