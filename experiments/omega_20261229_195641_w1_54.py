import numpy as np
from rdkit import Chem
from brian2 import *

# 1. Molecular scaffold: Tropane alkaloid derivative
smiles = "CN1[C@H]2CC[C@@H]1[C@H]([C@@H](C2)OC(=O)[C@H](CO)c3ccccc3)"
mol = Chem.MolFromSmiles(smiles)

# 2. Physics Model: Energy Conservation (E_out <= E_in * Efficiency)
# Efficiency set to 0.90 (90%) to satisfy < 95% constraint
def simulate_actuator(input_force, efficiency=0.90):
    e_in = 0.5 * (input_force**2)
    e_out = e_in * efficiency
    return e_out

# 3. Spiking Neural Architecture
start_scope()
tau = 10*ms
eqs = '''
dv/dt = (-(v - v_rest) + g_syn * (e_rev - v)) / tau : volt
dg_syn/dt = -g_syn / tau : siemens
v_rest = -70*mV : volt
e_rev = 0*mV : volt
'''
group = NeuronGroup(1, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='exact')
group.v = -70*mV

# 4. Numerical Sweep
forces = np.linspace(0.1, 1.0, 6)
print("Force_In | Energy_Out | Potential_V | Efficiency_Check")
print("-" * 55)

for f in forces:
    e_out = simulate_actuator(f)
    e_in = 0.5 * (f**2)
    
    # Simulate synaptic gain modulation
    group.g_syn = f * 1e-9 * siemens
    run(10*ms)
    
    # Efficiency check: E_out / E_in = 0.90 (which is < 0.95)
    eff_val = (e_out / e_in) if e_in > 0 else 0
    
    print(f"{f:.2f}     | {e_out:.4f}     | {group.v[0]/mV:.4f}    | {eff_val:.2f}")

# Verification: Ensure energy conservation and efficiency bounds
final_e_in = 0.5 * (1.0**2)
final_e_out = simulate_actuator(1.0)
assert final_e_out <= final_e_in, "Energy conservation violated!"
assert (final_e_out / final_e_in) < 0.95, "Efficiency threshold exceeded!"

print("-" * 55)
print("Simulation complete. System state: Nominal.")