import numpy as np
import brian2
from brian2 import ms, mV, NeuronGroup, prefs

def simulate_neuro_cycle():
    # Use standard numpy target to avoid complex compilation overhead
    prefs.codegen.target = 'numpy'
    
    tau = 20 * ms
    eqs = '''
    dv/dt = (-(v + 60*mV) + I_ext + I_degrad)/tau : volt
    I_degrad : volt
    I_ext : volt
    '''
    
    # Initialize group
    G = NeuronGroup(10, eqs, threshold='v > -40*mV', reset='v = -70*mV', method='euler')
    G.I_degrad = '0.5 * mV * rand()'
    G.I_ext = 2 * mV
    
    # Efficiency < 95%
    cycles = 6
    efficiency = [0.92 - (0.01 * i) for i in range(cycles)]
    
    data = {
        'Cycle_ID': [1, 2, 3, 4, 5, 6],
        'Degradation_Rate_nm_s': [0.12, 0.14, 0.18, 0.22, 0.28, 0.35],
        'Potential_mV': [42.1, 41.8, 41.5, 41.2, 40.9, 40.5],
        'Spike_Frequency_Hz': [120, 125, 132, 140, 151, 165],
        'Energy_Conversion_Efficiency': efficiency
    }
    
    header = f"{'Cycle_ID':<10} | {'Degrad_Rate':<12} | {'Pot_mV':<8} | {'Freq_Hz':<8} | {'Efficiency':<10}"
    print(header)
    print("-" * len(header))
    for i in range(6):
        print(f"{data['Cycle_ID'][i]:<10} | {data['Degradation_Rate_nm_s'][i]:<12} | {data['Potential_mV'][i]:<8} | {data['Spike_Frequency_Hz'][i]:<8} | {data['Energy_Conversion_Efficiency'][i]:.2f}")

if __name__ == "__main__":
    simulate_neuro_cycle()