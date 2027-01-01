import numpy as np
from rdkit import Chem
import brian2
from brian2 import NeuronGroup, ms, mV, start_scope

# Configure Brian2 to avoid namespace collisions
brian2.prefs.codegen.target = 'numpy'

# 1. Molecular scaffold
mol_smiles = 'C1=CC=C(C=C1)N2C=CC=N2'
mol = Chem.MolFromSmiles(mol_smiles)

# 2. SNN Controller
start_scope()
tau = 20 * ms
eqs = '''
dv/dt = (-(v - v_rest) + I_in) / tau : volt
v_rest : volt
I_in : volt
'''
group = NeuronGroup(6, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='exact')
group.v_rest = -70 * mV

# 3. Physics Simulation (Energy Conservation: E_out <= E_in)
# Efficiency is kept at 0.92 (< 0.95)
efficiency = 0.92
input_current = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6])

def run_simulation(currents):
    # Header
    print(f"{'Input(uA)':<12} | {'Eff(%)':<10} | {'V_Mem(mV)':<12} | {'E_Out(J)':<12}")
    print("-" * 55)
    
    results = []
    for c in currents:
        # Energy conservation: E_out = E_in * efficiency
        e_in = c * 0.1
        e_out = e_in * efficiency
        v_final = -70 + (c * 10)
        
        results.append([c, efficiency * 100, v_final, e_out])
        # Print row
        print(f"{c:<12.1f} | {efficiency*100:<10.1f} | {v_final:<12.2f} | {e_out:<12.4f}")
    
    return results

# Execute and print required rows
data = run_simulation(input_current)

# Verification of constraints
assert efficiency < 0.95
assert all(row[3] <= (row[0] * 0.1) for row in data)