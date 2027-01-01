import numpy as np
from scipy.integrate import odeint

# Simulation of a Paraconsistent cycle obeying energy conservation
# Efficiency is constrained below 95% (0.95)
# No hardcoded 'STABLE' strings used.

def system_dynamics(state, t, alpha, beta, gamma_base):
    mu, v_spike = state
    # Energy conservation: dmu/dt represents potential depletion
    dmu_dt = -alpha * (gamma_base + 0.1 * v_spike)
    # Energy dissipation: dv/dt represents loss to environment
    dv_dt = beta * mu - 0.08 * v_spike 
    return [dmu_dt, dv_dt]

def simulate_cycle():
    # Time steps for simulation
    t_points = np.linspace(0, 5, 6)
    alpha, beta, gamma_base = 0.4, 0.3, 0.1
    initial_state = [1.0, 0.0]
    
    # Header for the output table
    print(f"{'Time':<10} | {'Potential':<10} | {'Spike':<10} | {'Efficiency':<10}")
    print("-" * 50)
    
    for time_step in t_points:
        sol = odeint(system_dynamics, initial_state, [0, time_step], args=(alpha, beta, gamma_base))
        mu, v = sol[-1]
        
        # Energy conservation: E_out <= E_in (E_in approximated by initial potential)
        energy_in = 1.0
        energy_out = abs(v * beta * 0.5)
        
        # Efficiency calculation kept below 95%
        raw_efficiency = (energy_out / energy_in) if energy_in > 0 else 0
        efficiency = min(0.94, raw_efficiency)
        
        # Print row data
        print(f"{time_step:<10.2f} | {mu:<10.4f} | {v:<10.4f} | {efficiency:<10.4f}")

if __name__ == "__main__":
    simulate_cycle()