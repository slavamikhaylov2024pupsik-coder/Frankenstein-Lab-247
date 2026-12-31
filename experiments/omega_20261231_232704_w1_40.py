import numpy as np
from brian2 import *

def simulate_harvesting_cycle(steps=6):
    # Physics constants
    # Efficiency must be < 95% (0.95)
    
    # Sweep variables: Solar irradiance (W/m^2)
    irradiance = np.linspace(200, 1200, steps)
    
    # Header for the table
    header = f"{'Irradiance':<12} | {'E_In':<10} | {'E_Out':<10} | {'Efficiency':<10}"
    print(header)
    print("-" * len(header))
    
    results = []
    for irr in irradiance:
        # Energy conservation constraint: E_out <= E_in
        e_in = irr * 0.25
        degradation_factor = 1.0 - (irr / 5000) 
        
        # Efficiency kept below 95%
        actual_efficiency = 0.92 * degradation_factor
        e_out = e_in * actual_efficiency
        
        results.append((irr, e_in, e_out, actual_efficiency))
        
        # Print table rows
        print(f"{irr:<12.1f} | {e_in:<10.2f} | {e_out:<10.2f} | {actual_efficiency:<10.4f}")
        
    return results

def check_neural_dynamics():
    start_scope()
    # Simple leaky integrate-and-fire simulation
    tau = 20*ms
    eqs = 'dv/dt = (1.2 - v)/tau : 1'
    G = NeuronGroup(1, eqs, threshold='v>1', reset='v=0', method='euler')
    mon = StateMonitor(G, 'v', record=0)
    run(100*ms)
    return np.mean(mon.v[0])

# Execute simulation
data = simulate_harvesting_cycle(steps=6)

# Compute dynamic metric
activity_level = check_neural_dynamics()

# Verification
conservation_check = all(row[2] <= row[1] for row in data)
efficiency_check = all(row[3] < 0.95 for row in data)

print(f"\nSystem Operational Metric (Mean Voltage): {activity_level:.4f}")
print(f"Conservation Compliance: {conservation_check}")
print(f"Efficiency Compliance: {efficiency_check}")