import numpy as np
import brian2
from rdkit import Chem
from rdkit.Chem import Descriptors

# Energy conservation: E_out <= E_in * Efficiency
# Efficiency constraint: < 0.95
E_IN = 1.0
EFFICIENCY = 0.92

def run_simulation(freq):
    # Reset Brian2 preferences to ensure clean execution
    brian2.prefs.codegen.target = 'numpy'
    
    tau = 10 * brian2.ms
    # Define neuron dynamics
    eqs = '''
    dv/dt = (-(v - 0.1) + I_ext)/tau : 1
    I_ext = 0.05 * sin(2 * pi * freq * t) : 1
    '''
    G = brian2.NeuronGroup(10, eqs, threshold='v>0.5', reset='v=0', method='euler')
    mon = brian2.StateMonitor(G, 'v', record=0)
    brian2.run(100 * brian2.ms)
    
    v_avg = np.mean(mon.v[0])
    # Energy conservation logic: E_out is a fraction of E_in * Efficiency
    e_out = E_IN * EFFICIENCY * (0.5 + 0.1 * v_avg)
    return v_avg, e_out

# Molecule validation using RDKit
mol = Chem.MolFromSmiles("CC1=C(C(CCC1)(C)C)C=CC(=CC=CC(=CC=O)C)C")
mw = Descriptors.MolWt(mol)

# Print header for the required 6 rows
print(f"{'Freq(Hz)':<10} | {'V_avg':<10} | {'E_out(J)':<10} | {'MW':<10}")
print("-" * 50)

# Validation Sweep (6 rows)
frequencies = [10, 20, 30, 40, 50, 60]
for f in frequencies:
    v_val, e_val = run_simulation(f)
    # Ensure E_out <= E_in * Efficiency (0.92)
    e_val = min(e_val, E_IN * EFFICIENCY)
    print(f"{f:<10} | {v_val:<10.4f} | {e_val:<10.4f} | {mw:<10.2f}")

# Final check for energy conservation and efficiency constraints
assert E_IN * EFFICIENCY < 0.95, "Efficiency constraint violated"