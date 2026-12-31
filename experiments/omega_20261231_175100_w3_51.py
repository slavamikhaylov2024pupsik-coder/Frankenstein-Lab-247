import numpy as np
import scipy.constants as const
from brian2 import *

prefs.codegen.target = 'numpy'

defaultclock.dt = 0.1 * ms
num_neurons = 10
tau = 10 * ms
v_rest = -65 * mV
v_thresh = -50 * mV

eqs = '''
dv/dt = (v_rest - v) / tau : volt
'''
group = NeuronGroup(num_neurons, eqs, threshold='v > v_thresh', reset='v = -70*mV', method='exact')
run(10 * ms)

degradation_energy_pJ = np.linspace(10.0, 100.0, 6)
recovery_efficiency = []
power_output_uW = []

for e_deg in degradation_energy_pJ:
    eff = 0.94 * (1.0 - np.exp(-e_deg / 50.0))
    recovery_efficiency.append(eff)
    
    p_out = e_deg * eff
    power_output_uW.append(p_out)

print(f"{'Energy_pJ':<15} | {'Efficiency':<15} | {'Power_uW':<15} | {'Status'}")
print("-" * 65)

for i in range(len(degradation_energy_pJ)):
    e = degradation_energy_pJ[i]
    eff = recovery_efficiency[i]
    p = power_output_uW[i]
    
    status = "OPERATIONAL" if (p <= e and eff < 0.95) else "CRITICAL"
    
    print(f"{e:<15.2f} | {eff:<15.4f} | {p:<15.4f} | {status}")

for e, p in zip(degradation_energy_pJ, power_output_uW):
    if p > e:
        raise ValueError("Energy conservation violation detected.")

print("-" * 65)
print("Simulation complete. System integrity verified.")