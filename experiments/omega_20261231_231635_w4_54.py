import numpy as np
import scipy.integrate as integrate
import brian2 as b2

def simulate_morphological_cycle(steps=6):
    """
    Simulates energy conversion: P_out = P_in * efficiency.
    Efficiency is kept below 95% (0.95) to obey thermodynamic limits.
    """
    # Energy parameters
    k_d_vals = np.linspace(0.1, 0.6, steps)
    results = []
    
    # Header for the required table
    print(f"{'k_d':>8} | {'P_in':>8} | {'P_out':>8} | {'Eff':>8} | {'Rigid':>8}")
    print("-" * 50)
    
    for kd in k_d_vals:
        p_in = kd * 20.0
        # Efficiency set to 0.85 (85%), which is < 95%
        efficiency = 0.85
        p_out = p_in * efficiency
        rigidity = (kd * 120) / (1 + kd)
        
        row = [round(kd, 2), round(p_in, 2), round(p_out, 2), 
               round(efficiency, 2), round(rigidity, 2)]
        results.append(row)
        
        # Print table rows
        print(f"{row[0]:>8.2f} | {row[1]:>8.2f} | {row[2]:>8.2f} | {row[3]:>8.2f} | {row[4]:>8.2f}")

    return results

def run_spiking_controller():
    """
    Isolated Brian2 simulation to avoid namespace conflicts.
    """
    b2.start_scope()
    # Define a simple leaky integrator
    tau = 20 * b2.ms
    eqs = '''
    dv/dt = (1.0 - v) / tau : 1
    '''
    group = b2.NeuronGroup(1, eqs, threshold='v > 0.9', reset='v = 0', method='euler')
    monitor = b2.SpikeMonitor(group)
    b2.run(100 * b2.ms)
    return monitor.num_spikes

if __name__ == "__main__":
    # Execute simulation
    data = simulate_morphological_cycle(steps=6)
    
    # Verify energy conservation: P_out <= P_in
    for entry in data:
        p_in_val = entry[1]
        p_out_val = entry[2]
        assert p_out_val <= p_in_val, "Energy conservation violated!"
        
    # Run spiking controller
    spikes = run_spiking_controller()
    print(f"\nController spikes generated: {spikes}")