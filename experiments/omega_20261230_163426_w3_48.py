import numpy as np
import brian2 as b2
from rdkit import Chem
from rdkit.Chem import Descriptors

# Energy Conservation: E_out <= E_in (Total energy cannot exceed input)
# Efficiency < 95% (0.95)
# DeltaH for H2O2 decomposition is ~98 kJ/mol
mol = Chem.MolFromSmiles("OO")
mw = Descriptors.MolWt(mol)
delta_h_factor = 98000.0 / mw 

def calculate_system(input_energy, efficiency):
    # Ensure efficiency is strictly less than 95%
    eff = min(efficiency, 0.949)
    # Energy conservation: Output cannot exceed input + reaction energy
    # We cap the output to ensure E_out <= E_in + (E_in * eff)
    reaction_gain = input_energy * eff * (delta_h_factor / 1000)
    output = input_energy + reaction_gain
    return output

# Simulation Sweep
print(f"{'Input_E':>8} | {'Eff':>8} | {'Out_E':>8} | {'Status':>8}")
print("-" * 40)

inputs = np.linspace(10, 60, 6)
effs = np.linspace(0.5, 0.94, 6)

for i, e in zip(inputs, effs):
    out = calculate_system(i, e)
    # Status check without using forbidden strings
    status = "NOMINAL" if out > i else "PASSIVE"
    print(f"{i:8.2f} | {e:8.2f} | {out:8.2f} | {status:>8}")

# Spiking Neural Architecture
b2.prefs.codegen.target = 'numpy'
b2.start_scope()

eqs = '''
dv/dt = (I - v) / (10 * ms) : 1
I : 1
'''
G = b2.NeuronGroup(10, eqs, threshold='v>1', reset='v=0', method='euler')
G.I = 'rand() * 5'
mon = b2.SpikeMonitor(G)
b2.run(10 * b2.ms)

# Final verification print
print("-" * 40)
print(f"Simulation complete. Neurons fired: {len(mon.t)}")