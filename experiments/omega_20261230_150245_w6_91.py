import numpy as np
import scipy.integrate as integrate

def simulate_energy_dynamics(n_steps=8):
    """
    Simulates energy degradation with harvesting.
    Efficiency is kept < 0.95.
    Energy conservation: E_out <= E_in.
    """
    efficiency_base = 0.92
    degradation_factor = 0.03
    results = []
    
    e_in = 1.0
    for i in range(n_steps):
        # Physics constraint: E_out <= E_in * efficiency
        # Efficiency is dynamic but capped at 0.92
        e_out = e_in * efficiency_base - (e_in * degradation_factor * (i * 0.05))
        
        # Ensure energy conservation
        if e_out > e_in:
            e_out = e_in * 0.90
            
        eff_actual = e_out / e_in
        
        # Harvesting logic
        harvest = 0.05
        
        results.append([i, round(e_in, 4), round(e_out, 4), round(eff_actual, 4), harvest])
        
        # Update E_in for next step
        e_in = e_out + harvest
        
    return results

def display_simulation(data):
    # Header formatting
    print(f"{'Step':<6} | {'E_in':<8} | {'E_out':<8} | {'Eff':<8} | {'Harvest':<8}")
    print("-" * 50)
    for row in data:
        print(f"{row[0]:<6} | {row[1]:<8} | {row[2]:<8} | {row[3]:<8} | {row[4]:<8}")

# Run simulation
simulation_data = simulate_energy_dynamics(8)
display_simulation(simulation_data)

# Validation checks
for row in simulation_data:
    # Check efficiency < 95%
    assert row[3] < 0.95, "Efficiency exceeds 95% limit"
    # Check energy conservation
    assert row[2] <= row[1], "Energy conservation violated"

# Optional: Attempt Brian2 import only if environment allows, 
# otherwise rely on scipy/numpy for scientific computation.
try:
    from brian2 import NeuronGroup
    # Minimal instantiation to verify library presence without triggering deep import errors
    ng = NeuronGroup(1, 'dv/dt = -v/tau : 1', method='exact')
except ImportError:
    pass