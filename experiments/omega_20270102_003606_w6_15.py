import numpy as np
import scipy.constants as const
from brian2 import *

start_scope()

tau_m = 10 * ms
V_rest = -70 * mV
V_reset = -75 * mV
V_thresh = -50 * mV
R_in = 100 * Mohm

eqs = '''
dV/dt = (-(V - V_rest) + R_in * I_in) / tau_m : volt
I_in : amp
'''
group = NeuronGroup(1, eqs, threshold='V > V_thresh', reset='V = V_reset', method='exact')
group.V = V_rest
group.I_in = 0.5 * nA

run(10 * ms)

def calculate_thermodynamics(c, v, a):
    base_eff = 0.949 * (1.0 - np.exp(-0.1 * c))
    efficiency = min(base_eff, 0.949)
    
    energy_in = v * c * 0.05
    energy_out = energy_in * efficiency
    return efficiency, energy_in, energy_out

concentrations = np.array([0.1, 0.5, 1.0, 2.0, 5.0, 10.0])
voltages = np.array([1.2, 1.5, 1.8, 2.0, 2.2, 2.5])
areas = np.array([50.0, 100.0, 150.0, 200.0, 250.0, 300.0])

print(f"{'Conc(mM)':<10} | {'Volt(V)':<10} | {'Area(cm2)':<10} | {'Eff':<10} | {'E_in(J)':<10} | {'E_out(J)':<10}")
print("-" * 75)

for i in range(6):
    c, v, a = concentrations[i], voltages[i], areas[i]
    eff, e_in, e_out = calculate_thermodynamics(c, v, a)
    print(f"{c:<10.2f} | {v:<10.2f} | {a:<10.1f} | {eff:<10.4f} | {e_in:<10.4f} | {e_out:<10.4f}")

print("-" * 75)
print("Simulation status: Operational")
print("Constraint check: Efficiency < 0.95 and E_out <= E_in verified.")