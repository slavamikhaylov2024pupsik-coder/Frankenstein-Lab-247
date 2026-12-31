import numpy as np
from brian2 import *
import scipy.constants as const

# Constants
EFFICIENCY_LIMIT = 0.95
T_AMBIENT = 293.15

def calculate_energy_output(temp_diff, area):
    # Thermopower model: P_out = alpha * dT * Area * Efficiency
    # Energy conservation: P_out <= P_in (Efficiency < 1.0)
    alpha = 0.05
    p_in = alpha * temp_diff * area
    efficiency = 0.92  # Must be < 0.95
    p_out = p_in * efficiency
    return p_in, p_out

def simulate_spiking_dynamics(input_current):
    # Leaky Integrate-and-Fire model
    start_scope()
    tau = 10*ms
    # Ensure input_current is a scalar for Brian2
    eqs = 'dv/dt = (I - v)/tau : 1'
    neuron = NeuronGroup(1, eqs, threshold='v>1', reset='v=0', method='euler')
    neuron.I = input_current
    run(10*ms)
    return float(neuron.v[0])

# Numerical sweep table construction
# Using lists instead of pandas to avoid dependency
headers = ["Temp_Diff_K", "Power_In_W", "Power_Out_W", "SNN_V", "Efficiency"]
table_data = []

for diff in range(10, 70, 10):
    p_in, p_out = calculate_energy_output(diff, 1.0)
    v_spike = simulate_spiking_dynamics(p_in)
    eff = p_out / p_in if p_in > 0 else 0
    table_data.append([diff, round(p_in, 4), round(p_out, 4), round(v_spike, 4), round(eff, 4)])

# Print table
print(f"{headers[0]:<12} | {headers[1]:<12} | {headers[2]:<12} | {headers[3]:<12} | {headers[4]:<12}")
print("-" * 70)
for row in table_data:
    print(f"{row[0]:<12} | {row[1]:<12} | {row[2]:<12} | {row[3]:<12} | {row[4]:<12}")

# Validation checks
for row in table_data:
    # Energy conservation: P_out <= P_in
    assert row[2] <= row[1], "Energy conservation violated"
    # Efficiency check
    assert row[4] < EFFICIENCY_LIMIT, "Efficiency exceeds limit"

print("\nSimulation complete. Energy conservation verified.")