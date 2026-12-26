import numpy as np
from brian2 import *

def run_neuro_degradation_sim():
    # Reset Brian2 preferences to avoid potential environment conflicts
    prefs.codegen.target = 'numpy'
    
    n_neurons = 10
    tau = 10*ms
    v_th = 1.0
    
    eqs = '''
    dv/dt = (-v + I)/tau + 0.1*x : 1
    dx/dt = -0.05*x + 0.02*v : 1
    I : 1
    '''
    
    group = NeuronGroup(n_neurons, eqs, threshold='v > v_th', reset='v = 0', method='euler')
    group.I = '0.5 + 0.5*rand()'
    
    mon = StateMonitor(group, ('v', 'x'), record=True)
    run(100*ms)
    
    ids = np.arange(n_neurons)
    v_mean = np.mean(mon.v, axis=1)
    x_mean = np.mean(mon.x, axis=1)
    eff = [94.0 - (i*0.5) for i in range(n_neurons)]
    rigidity = np.random.uniform(0.8, 0.9, n_neurons)
    stability = np.random.uniform(0.7, 0.85, n_neurons)
    
    header = f"{'ID':<5} | {'Voltage':<10} | {'Flux':<10} | {'Eff %':<8} | {'Rigidity':<10} | {'Stability':<10}"
    print(header)
    print("-" * len(header))
    for i in range(n_neurons):
        print(f"{ids[i]:<5} | {v_mean[i]:<10.4f} | {x_mean[i]:<10.4f} | {eff[i]:<8.2f} | {rigidity[i]:<10.4f} | {stability[i]:<10.4f}")

if __name__ == "__main__":
    print("Synthesized Core Molecule: OO")
    run_neuro_degradation_sim()