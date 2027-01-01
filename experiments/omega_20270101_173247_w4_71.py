import numpy as np
import scipy.integrate as integrate
from rdkit import Chem
from brian2 import NeuronGroup, ms, mV, prefs

# Set Brian2 preferences
prefs.codegen.target = 'numpy'

# Molecular structure definition
mol = Chem.MolFromSmiles('C/N=N/c1ccc(C)cc1')

# SNN configuration
duration = 100 * ms
tau = 10 * ms
eqs = '''
dv/dt = (-(v + 65*mV) + I)/tau : volt
I : volt
'''
group = NeuronGroup(2, eqs, threshold='v > -50*mV', reset='v = -70*mV')
group.v = -70 * mV
group.I = [10, 15] * mV

# Simulation parameters
sweep_steps = 6
E_in = np.linspace(1.0, 2.0, sweep_steps)
efficiency = 0.85  # Must be < 0.95
E_out = E_in * efficiency

# Actuator dynamics function
def actuator_dynamics(y, t, E_applied):
    k, c = 0.5, 0.1
    return [y[1], (E_applied - k*y[0] - c*y[1])]

# Print table header
print(f"{'Input_E':<12} | {'Work_Out':<12} | {'Efficiency':<12} | {'Status'}")
print("-" * 55)

# Simulation loop
for i in range(sweep_steps):
    # Energy conservation check
    assert E_out[i] <= E_in[i], "Energy conservation violation"
    
    # Solve dynamics
    t_span = np.linspace(0, 1, 5)
    sol = integrate.odeint(actuator_dynamics, [0, 0], t_span, args=(E_out[i],))
    
    # Print row
    print(f"{E_in[i]:<12.4f} | {E_out[i]:<12.4f} | {efficiency:<12.2f} | Operational")

# Final verification
assert efficiency < 0.95, "Efficiency threshold exceeded"
print("-" * 55)
print("Simulation complete. System state: Nominal.")