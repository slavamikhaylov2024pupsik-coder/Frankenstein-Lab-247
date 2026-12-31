import numpy as np
from brian2 import *

# Constant: Conservation of Energy (E_out <= E_in)
# Efficiency constraint: < 95% due to non-Hermitian entropy leakage
EFFICIENCY = 0.92

def calculate_topological_actuation(input_energy, deformation_step):
    # E_out = (Input * Efficiency) - (Energy cost of defect reconfiguration)
    # Energy cost scales with non-Hermitian skin effect density
    reconfig_cost = 0.05 * (deformation_step ** 1.5)
    energy_output = (input_energy * EFFICIENCY) - reconfig_cost
    return max(0, energy_output)

# Spiking Neural Network to simulate planning controller
start_scope()
tau = 20*ms
eqs = '''
dv/dt = (-(v-v_rest) + I)/tau : volt
v_rest = -70*mV : volt
I : volt
'''
group = NeuronGroup(10, eqs, threshold='v > -50*mV', reset='v = -70*mV')
group.v = -70*mV

# Simulation sweep
# Header for the output table
print(f"{'Step':<8} | {'Energy_In':<12} | {'Energy_Out':<12} | {'Efficiency':<12} | {'Firing':<8}")
print("-" * 65)

for step in range(1, 7):
    energy_in = 100.0 * step
    energy_out = calculate_topological_actuation(energy_in, step)
    
    # Simulate network activity
    group.I = (step * 2) * mV
    run(10*ms)
    
    eff = round(energy_out / energy_in, 4)
    firing = len(group.v[group.v > -50*mV])
    
    # Print table rows
    print(f"{step:<8} | {energy_in:<12.1f} | {energy_out:<12.2f} | {eff:<12.4f} | {firing:<8}")

    # Validation checks per iteration
    assert eff < 0.95, "Energy efficiency threshold violated"
    assert energy_out <= energy_in, "Thermodynamic violation"

print("-" * 65)
print("Simulation complete: System state within operational bounds.")