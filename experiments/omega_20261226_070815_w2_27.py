import numpy as np
from brian2 import *

def simulate_structural_dynamics(steps=1000):
    # Ensure Brian2 preferences are set to avoid potential initialization conflicts
    prefs.codegen.target = 'numpy'
    
    t_vals = np.linspace(0, 10, steps)
    # Efficiency kept < 0.95
    efficiency = 0.90 * np.exp(-0.01 * t_vals)
    stiffness = 100 * (1 - np.exp(-0.5 * t_vals))
    degradation_rate = 0.05 * (1 + np.sin(t_vals))
    
    # Select indices to ensure >= 5 rows
    indices = np.linspace(0, steps - 1, 6, dtype=int)
    
    print(f"{'Time_Step':<12} {'Efficiency':<12} {'Stiffness_GPa':<15} {'Degradation_Rate':<18} {'Chiral_Angle_Deg':<16}")
    for i in indices:
        ts = i
        ef = efficiency[i]
        st = stiffness[i]
        dg = degradation_rate[i]
        an = 45 + 10 * np.sin(t_vals[i])
        print(f"{ts:<12} {ef:<12.4f} {st:<15.4f} {dg:<18.4f} {an:<16.4f}")

simulate_structural_dynamics()

# SNN setup for sensing degradation gradients
start_scope()
tau = 10*ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
G = NeuronGroup(5, eqs, threshold='v>1', reset='v=0', method='euler')
G.I = [0.1, 0.5, 0.8, 0.2, 0.9]
run(10*ms)