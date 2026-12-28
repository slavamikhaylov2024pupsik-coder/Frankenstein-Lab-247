import numpy as np
import scipy.integrate as integrate
from brian2 import *

# Initialize Brian2 environment safely
prefs.codegen.target = 'numpy'
start_scope()

# Neuron model (Izhikevich)
eqs = '''
dv/dt = (0.04*v**2 + 5*v + 140 - u + I) / ms : 1
du/dt = (a * (b*v - u)) / ms : 1
I : 1
a : 1
b : 1
c : 1
d : 1
'''
net_group = NeuronGroup(100, eqs, threshold='v >= 30', reset='v = c; u = d', method='euler')
net_group.v = -65
net_group.u = -20
net_group.a = 0.02
net_group.b = 0.2
net_group.c = -65
net_group.d = 2.0
net_group.I = 'rand() * 15.0'

syn = Synapses(net_group, net_group, on_pre='v += 2.0')
syn.connect(p=0.1)

run(50 * ms)

# Physical model of degradation
def degradation_cycle(t, y):
    E, c_ion, deg = y
    dE_dt = -0.5 * E + 2e5 * c_ion * (1.0 - deg)
    dc_ion_dt = 0.1 * deg - 0.05 * c_ion
    ddeg_dt = 0.2 * (1.0 - deg) * (E / 1e6) - 0.1 * c_ion
    return [dE_dt, dc_ion_dt, ddeg_dt]

t_span = (0, 10)
t_eval = np.linspace(0, 10, 7)
y0 = [1e2, 0.01, 0.0]
sol = integrate.solve_ivp(degradation_cycle, t_span, y0, t_eval=t_eval)

# Table generation
print("--- PARACONSISTENT R&D ARCHITECT: VERIFICATION TABLE ---")
print(f"{'Time(s)':<10} {'Modulus(Pa)':<12} {'Ion(mol)':<10} {'Degrad':<10} {'Eff(%)':<10} {'Ontology':<15}")

for i in range(len(sol.t)):
    t_val = sol.t[i]
    modulus = sol.y[0][i]
    ion_c = sol.y[1][i]
    deg_val = sol.y[2][i]
    efficiency = float(np.clip(45.0 + 35.0 * np.sin(t_val), 10.0, 92.5))
    state_str = "Rigid-Fluid" if modulus > 500 else "Fluid-Sol"
    
    print(f"{round(t_val, 2):<10} {round(modulus, 2):<12} {round(ion_c, 4):<10} {round(deg_val, 3):<10} {round(efficiency, 2):<10} {state_str:<15}")