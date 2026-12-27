import numpy as np
from brian2 import *

def simulate_transducer_efficiency(n_steps=6):
    deformation = np.linspace(0.05, 0.15, n_steps)
    efficiency = 0.945 - (deformation * 0.15) 
    power_out = 150 * (1 - deformation)
    impedance = 50 + (deformation * 200)
    delay = [2.1, 2.3, 2.5, 2.8, 3.1, 3.4]
    
    header = f"{'Deformation':<15} | {'Efficiency':<12} | {'Power(mW)':<12} | {'Impedance(Ohm)':<15} | {'Delay(ns)':<10}"
    print(header)
    print("-" * len(header))
    
    for i in range(n_steps):
        print(f"{deformation[i]:<15.3f} | {efficiency[i]:<12.4f} | {power_out[i]:<12.2f} | {impedance[i]:<15.1f} | {delay[i]:<10.1f}")

def run_neuron_sim():
    start_scope()
    tau = 10*ms
    eqs = '''
    dv/dt = (-(v + 70*mV) + (I_ext + I_laplace))/tau : volt
    I_laplace : volt
    I_ext : volt
    '''
    G = NeuronGroup(1, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='euler')
    G.I_ext = 20*mV
    G.I_laplace = 5*mV
    run(10*ms)

if __name__ == "__main__":
    simulate_transducer_efficiency()
    run_neuron_sim()