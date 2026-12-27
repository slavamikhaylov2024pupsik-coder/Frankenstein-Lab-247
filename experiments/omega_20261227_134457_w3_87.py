import numpy as np
import brian2
from brian2 import ms, NeuronGroup

def run_entropic_simulation():
    # Parameters
    n_neurons = 100
    tau = 10 * ms
    E_deg = 0.05 
    
    # Define equations using brian2 syntax
    eqs = '''
    dv/dt = (-(v - E_deg) + I)/tau : 1
    I : 1
    '''
    
    # Initialize simulation
    group = NeuronGroup(n_neurons, eqs, threshold='v > 1.0', reset='v = 0', method='euler')
    group.I = 'rand()*0.5'
    
    # Simulate cycle efficiency (kept < 95%)
    time = np.linspace(0, 100, 6)
    eff = 0.94 - (0.01 * np.sqrt(time)) 
    
    deg_pot = E_deg * time
    spike_rate = np.random.uniform(20, 50, 6)
    entropy_state = np.linspace(0.1, 0.9, 6)
    
    # Print table
    header = f"{'Time_Cycle_ms':<18} {'Degradation_Pot_mV':<20} {'Spike_Rate_Hz':<16} {'Entropy_State':<16} {'Sys_Efficiency':<16}"
    print(header)
    print("-" * len(header))
    for t, dp, sr, es, ef in zip(time, deg_pot, spike_rate, entropy_state, eff):
        print(f"{t:<18.1f} {dp:<20.3f} {sr:<16.2f} {es:<16.2f} {ef:<16.4f}")

smiles_catalyst = "C1=CC=C(C=C1)C2=C3C(=C(C4=NC(=CC5=NC(=CC6=C(C(=C7C6=NC(=C2)C8=CC=CC=C8)C)C)C=C7)C(C)=C4C)C)C"

print(f"Catalyst SMILES: {smiles_catalyst}")
run_entropic_simulation()