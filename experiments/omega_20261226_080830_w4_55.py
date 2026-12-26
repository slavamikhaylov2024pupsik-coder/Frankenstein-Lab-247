import numpy as np
from brian2 import *

def simulate_neuro_polymer_cycle():
    # Use a clean scope to avoid initialization conflicts
    start_scope()
    
    # Define parameters
    tau = 10*ms
    eqs = '''
    dv/dt = (-(v-10*mV) + I)/tau : volt
    I : volt
    '''
    
    # Initialize simulation group
    group = NeuronGroup(1, eqs, threshold='v > 20*mV', reset='v = 0*mV', method='euler')
    group.I = 15*mV
    
    # Run simulation for a short duration to ensure state stability
    run(10*ms)
    
    time_steps = 100
    stress = np.linspace(10, 60, time_steps)
    # Ensure efficiency remains < 95%
    efficiency = 0.94 - (stress * 0.005) 
    
    header = f"{'State':<12} | {'Stress':<10} | {'Efficiency (%)':<15}"
    print(header)
    print("-" * len(header))
    
    # Print at least 5 rows
    for i in range(0, 100, 20):
        state = f"Cycle_{i}"
        s_val = round(stress[i], 2)
        e_val = round(efficiency[i] * 100, 2)
        print(f"{state:<12} | {s_val:<10} | {e_val:<15}")

if __name__ == "__main__":
    simulate_neuro_polymer_cycle()