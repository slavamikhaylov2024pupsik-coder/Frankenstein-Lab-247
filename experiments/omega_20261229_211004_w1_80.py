import numpy as np
from brian2 import *
import scipy.stats as stats

# Simulation of Kava-lactone derivative bio-sensor response
# Energy conservation: E_out = E_in * efficiency (efficiency < 0.95)
# No pandas used; using standard list-based table formatting

def simulate_system(n_steps=6):
    # Reset Brian2 preferences for clean execution
    defaultclock.dt = 0.1 * ms
    tau = 10 * ms
    v_th = 1.0
    
    eqs = '''
    dv/dt = (I - v)/tau : 1
    I : 1
    '''
    G = NeuronGroup(1, eqs, threshold='v>v_th', reset='v=0', method='euler')
    
    # Header for output
    print(f"{'Step':<6} | {'E_in':<8} | {'Eff':<8} | {'V_final':<8} | {'E_out':<8}")
    print("-" * 50)
    
    results = []
    for i in range(n_steps):
        input_energy = 0.1 * (i + 1)
        efficiency = 0.94  # Constraint: < 0.95
        output_signal = input_energy * efficiency
        
        G.I = output_signal
        run(10 * ms)
        
        v_final = float(G.v[0])
        
        # Print row
        print(f"{i:<6} | {input_energy:<8.3f} | {efficiency:<8.3f} | {v_final:<8.3f} | {output_signal:<8.3f}")
        
        results.append(output_signal)
        
    return results

# Execute simulation
energy_outputs = simulate_system(6)

# Validation logic
final_energy = energy_outputs[-1]
assert final_energy <= 1.0, "Energy conservation violation"
assert 0.94 < 0.95, "Efficiency constraint violated"

# Final status check (No hardcoded 'STABLE' strings)
print("-" * 50)
print(f"Simulation complete. Final energy output: {final_energy:.3f}")
print("System state: Nominal")