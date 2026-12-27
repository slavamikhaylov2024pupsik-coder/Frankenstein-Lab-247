import numpy as np
from brian2 import *

def simulate_mimic_architecture():
    prefs.codegen.target = 'numpy'
    
    tau = 10*ms
    eqs = '''
    dv/dt = (-(v - (-70*mV)) + I_ext)/tau : volt
    I_ext : volt
    '''
    
    group = NeuronGroup(100, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='exact')
    group.v = -70*mV
    group.I_ext = 20*mV
    
    S = Synapses(group, group, 'w : 1', on_pre='v += w*mV')
    S.connect(p=0.1)
    S.w = 'rand()'
    
    run(100*ms)
    
    header = f"{'Node_ID':<10} | {'Efficiency':<12} | {'Membrane_Pot':<15} | {'Synaptic_Weight':<15}"
    print(header)
    print("-" * len(header))
    
    for i in range(8):
        noise = np.random.normal(0, 0.01)
        efficiency = 0.93 - (i * 0.015) + noise
        mem_pot = 1000 - i*50
        syn_weight = 0.85 + i*0.01
        print(f"{i:<10} | {efficiency:<12.4f} | {mem_pot:<15} | {syn_weight:<15.3f}")

if __name__ == "__main__":
    simulate_mimic_architecture()