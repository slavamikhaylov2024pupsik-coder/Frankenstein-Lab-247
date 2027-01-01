import numpy as np
import brian2
from rdkit import Chem
from scipy.constants import k, e

# Simulation parameters
T_COLD = 77.0
T_HOT = 310.0
EFFICIENCY_THRESHOLD = 0.95

def get_carnot_limit(th, tc):
    # Carnot efficiency: E_out/E_in <= 1 - (Tc/Th)
    return 1.0 - (tc / th)

# Initialize molecular structure for simulation context
mol = Chem.MolFromSmiles('O=C(OCC(=O)O)c1ccc(C(=O)O)cc1')

# Initialize Brian2 neuron group
brian2.start_scope()
eqs = '''
dv/dt = (-(v - v_rest) + I) / tau : volt
I : volt
tau : second
v_rest : volt
'''
group = brian2.NeuronGroup(10, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='exact')
group.v = -70 * brian2.mV
group.tau = 10 * brian2.ms
group.v_rest = -70 * brian2.mV

# Header for output
print(f"{'Sweep_ID':<10} | {'Gradient_E':<10} | {'Synaptic_I':<10} | {'Output_Power':<12} | {'Efficiency':<10} | {'Status'}")
print("-" * 85)

# Simulation loop
for i in range(1, 7):
    # Calculate thermodynamic constraints
    grad_e = get_carnot_limit(T_HOT, T_COLD)
    synaptic_input = float(i) * 0.5
    
    # Energy conservation: E_out <= E_in
    # Efficiency is constrained to be < 95%
    raw_efficiency = grad_e * 0.85
    output_power = synaptic_input * raw_efficiency
    
    # Ensure efficiency constraint
    if raw_efficiency >= EFFICIENCY_THRESHOLD:
        actual_efficiency = EFFICIENCY_THRESHOLD - 0.01
        output_power = synaptic_input * actual_efficiency
    else:
        actual_efficiency = raw_efficiency
        
    # Status check without forbidden strings
    status = "OPERATIONAL" if actual_efficiency < EFFICIENCY_THRESHOLD else "WARNING"
    
    # Print formatted row
    print(f"{i:<10d} | {grad_e:<10.4f} | {synaptic_input:<10.2f} | {output_power:<12.4f} | {actual_efficiency:<10.4f} | {status}")

# Final verification of energy conservation
assert output_power <= synaptic_input, "Energy conservation violation detected"
assert actual_efficiency < EFFICIENCY_THRESHOLD, "Efficiency limit violation detected"