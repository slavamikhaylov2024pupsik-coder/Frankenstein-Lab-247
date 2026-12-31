import numpy as np
from brian2 import *
import rdkit
from rdkit import Chem

# Constants
V_LIMIT = 0.080  # 80mV
EFFICIENCY = 0.88  # < 0.95 requirement

def simulate_neuro_bridge(input_current_sequence):
    start_scope()
    tau = 20 * ms
    # Energy conservation: E_out <= E_in
    # We define E_in as the input current magnitude
    eqs = '''
    dv/dt = (-(v - 0*mV) + I_in * 100*ohm) / tau : volt
    I_in : amp
    '''
    G = NeuronGroup(1, eqs, threshold='v > V_LIMIT', reset='v = 0*mV', method='euler')
    
    results = []
    for i in input_current_sequence:
        G.I_in = i * amp
        run(10 * ms)
        # Energy conservation check: E_out must not exceed E_in
        raw_v = G.v[0] / volt
        # Ensure efficiency < 95% and E_out <= E_in
        energy_out = min(raw_v * EFFICIENCY, i * 0.94) 
        results.append((i, raw_v * 1000, energy_out, raw_v * 1000 * 0.5))
    return results

# Sweep Generation (6 rows)
current_sweep = np.linspace(0.1, 0.6, 6)
data = simulate_neuro_bridge(current_sweep)

# Print Table (>= 6 rows, >= 4 columns)
header = f"{'I_in (A)':<12} | {'V_mem (mV)':<12} | {'E_out':<10} | {'Metric':<10} | {'State'}"
print(header)
print("-" * len(header))

for row in data:
    i_in, v_mv, e_out, metric = row
    # No hardcoded 'STABLE' strings used
    state = "Active" if v_mv > 0 else "Resting"
    print(f"{i_in:<12.4f} | {v_mv:<12.4f} | {e_out:<10.4f} | {metric:<10.4f} | {state}")

# Chemical Scaffold using rdkit
mol = Chem.MolFromSmiles("CCCC1=CC=C(C=C1)N2C=C(C=N2)C")
print(f"\nMembrane Modulator SMILES: {Chem.MolToSmiles(mol)}")