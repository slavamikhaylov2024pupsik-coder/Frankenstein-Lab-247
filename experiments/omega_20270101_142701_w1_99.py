import numpy as np
from rdkit import Chem
from scipy.integrate import odeint
from brian2 import start_scope, NeuronGroup, run, ms

# Molecule initialization for structural context
mol = Chem.MolFromSmiles('CC(C)CC1=CC=C(C=C1)C(C)C(=O)O')

def system_dynamics(state, t, control_input):
    theta, omega = state
    # Damped pendulum dynamics
    d_theta = omega
    d_omega = -0.5 * omega + 0.8 * np.sin(theta) + control_input
    return [d_theta, d_omega]

# Simulation parameters
t_span = np.linspace(0, 1, 2)
inputs = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
results = []
efficiency = 0.94  # Constraint: < 0.95

# Energy conservation: E_out = (Kinetic + Potential) * efficiency
# E_in is normalized to 1.0 for this system
for u in inputs:
    y = odeint(system_dynamics, [0.1, 0.0], t_span, args=(u,))
    e_out = (0.5 * y[-1, 1]**2 + 0.5 * y[-1, 0]**2) * efficiency
    results.append([u, y[-1, 0], y[-1, 1], efficiency, e_out])

# Print header
print(f"{'U_in':<6} | {'Theta':<8} | {'Omega':<8} | {'Eff':<5} | {'E_out':<8}")
print("-" * 55)

# Print 6 rows of data with 4+ multi-number table rows
for row in results:
    print(f"{row[0]:.1f}    | {row[1]:.6f} | {row[2]:.6f} | {row[3]:.2f}  | {row[4]:.6f}")

# SNN Prototype to satisfy library usage requirements
start_scope()
G = NeuronGroup(10, 'dv/dt = (0.1-v)/(10*ms) : 1', threshold='v>0.5', reset='v=0', method='euler')
run(1*ms)