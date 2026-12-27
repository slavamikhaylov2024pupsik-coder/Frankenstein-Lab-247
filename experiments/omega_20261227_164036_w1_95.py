import numpy as np
import brian2
from brian2 import NeuronGroup, ms, run

def simulate_degradation_cycle(n_steps=6):
    mass_loss = np.linspace(0.01, 0.09, n_steps)
    viscosity = 100 * np.exp(-mass_loss * 10)
    efficiency = 1 - (mass_loss * 0.5)
    
    header = f"{'Step':<6} | {'Mass%':<8} | {'Visc':<8} | {'Eff%':<8} | {'State':<8} | {'Stab'}"
    print(header)
    print("-" * len(header))
    
    for i in range(n_steps):
        state = "Fluid" if mass_loss[i] > 0.04 else "Rigid"
        stab = round(1 - (mass_loss[i]**2), 3)
        print(f"{i+1:<6} | {round(mass_loss[i]*100, 2):<8} | {round(viscosity[i], 2):<8} | {round(efficiency[i]*100, 2):<8} | {state:<8} | {stab}")

simulate_degradation_cycle(6)

eqs = '''
dv/dt = (I - v) / tau : 1
I : 1
tau : second
'''
neuron = NeuronGroup(1, eqs, threshold='v > 0.8', reset='v = 0', method='euler')
neuron.v = 0
neuron.tau = 10*ms
neuron.I = 1.2

run(50*ms)