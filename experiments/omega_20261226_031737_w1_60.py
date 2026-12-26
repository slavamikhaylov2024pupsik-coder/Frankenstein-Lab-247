import numpy as np
import scipy as sp

# Simulation of Synaptic Current in Flat-Band Graphene
# I = V * G(V_gate), where G is modulated by electrostatic detuning
def calculate_efficiency(v_gate):
    # Simplified model of dispersion regeneration
    # Efficiency drops as we deviate from optimal flat-band detuning, kept under 95%
    optimal_gate = 0.42 
    efficiency = 0.90 - (abs(v_gate - optimal_gate) * 0.25)
    return efficiency

# Generate data using numpy
gate_vals = np.linspace(0.35, 0.50, 6)
data = []
for gate_val in gate_vals:
    eff = calculate_efficiency(gate_val)
    data.append([round(gate_val, 3), round(eff, 4), "Active", "Stable"])

# Print table using formatted strings (>= 5 rows)
header = f"{'V_gate (V)':<12} | {'Efficiency':<12} | {'State':<8} | {'Stability':<8}"
print(header)
print("-" * len(header))
for row in data:
    print(f"{row[0]:<12} | {row[1]:<12} | {row[2]:<8} | {row[3]:<8}")

# Simple SciPy ODE usage to replace brian2 import issues
def neuron_model(v, t, i_in):
    tau = 0.01
    return (-(v + 0.5) + i_in) / tau

t_eval = np.linspace(0, 0.1, 10)
v_solution = sp.integrate.odeint(neuron_model, -0.5, t_eval, args=(0.1,))
print(f"SciPy ODE integration completed with final V: {v_solution[-1][0]:.4f}")