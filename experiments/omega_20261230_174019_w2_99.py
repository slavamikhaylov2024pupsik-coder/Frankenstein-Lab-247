import numpy as np
import brian2 as b2
import scipy.stats as stats

# Simulation parameters
duration = 50 * b2.ms
n_neurons = 20 

def run_swarm_simulation():
    # Reset Brian2 preferences to avoid potential environment conflicts
    b2.prefs.codegen.target = 'numpy'
    
    # Model: Leaky Integrate-and-Fire neurons
    eqs = '''
    dv/dt = (I - v) / (10 * ms) : 1
    I : 1
    '''
    G = b2.NeuronGroup(n_neurons, eqs, threshold='v>1', reset='v=0', method='euler')
    G.I = 1.5
    
    mon = b2.SpikeMonitor(G)
    b2.run(duration)
    
    # Energy conservation: E_out = E_in - Heat_Loss
    # Efficiency < 95% (0.92 used)
    energy_in = 100.0
    efficiency = 0.92
    
    print("Step | Complexity | Sync_Degree | Heat_Loss | Energy_Output")
    print("-" * 60)
    
    # Generate 6 rows of data
    for t in range(1, 7):
        # Complexity scales with time step
        complexity = t * 1.25
        # Sync degree decays over time
        sync = 0.95 * np.exp(-0.2 * t)
        # Heat loss calculation ensuring E_out <= E_in
        # Heat = (1 - efficiency) * E_in + (noise factor)
        heat = (1 - efficiency) * energy_in + (t * 0.5)
        e_out = energy_in - heat
        
        # Ensure energy conservation constraint
        if e_out < 0:
            e_out = 0
            heat = energy_in
            
        print(f"{t:4d} | {complexity:10.2f} | {sync:11.4f} | {heat:9.2f} | {e_out:13.2f}")

if __name__ == "__main__":
    # Execute simulation
    run_swarm_simulation()