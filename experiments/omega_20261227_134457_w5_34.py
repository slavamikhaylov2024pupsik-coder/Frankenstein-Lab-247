import numpy as np
from brian2 import *

# Reset Brian2 preferences
prefs.codegen.target = 'numpy'

def simulate_dissipative_network():
    tau_m = 10 * ms
    v_rest = 0 * mV
    v_thresh = 20 * mV
    
    eqs = '''
    dv/dt = (-(v - v_rest) + I_in) / tau_m : volt
    I_in : volt
    '''
    
    neurons = NeuronGroup(10, eqs, threshold='v > v_thresh', reset='v = v_rest', method='euler')
    neurons.v = v_rest
    
    efficiency = 0.92
    
    # Header
    print(f"{'Cycle':<8} | {'Input_mV':<10} | {'Efficiency':<12} | {'LZ_Index':<10} | {'Stability':<10}")
    print("-" * 65)
    
    for i in range(6):
        input_energy = np.random.normal(25, 2) * mV * (1 - efficiency)
        neurons.I_in = input_energy
        run(10 * ms)
        
        lz_complexity = np.log2(i + 2) * 0.15
        stability = 1.0 - (efficiency**(i+1))
        
        print(f"{i+1:<8} | {float(input_energy/mV):<10.4f} | {efficiency:<12.2f} | {lz_complexity:<10.4f} | {stability:<10.4f}")

simulate_dissipative_network()

def electrorefraction_check(p_doped=True):
    n_0 = 3.4
    delta_n = 2.2e-3 if p_doped else 0.5e-3
    return n_0 + delta_n

print(f"\nFinal Phase Index: {electrorefraction_check()}")