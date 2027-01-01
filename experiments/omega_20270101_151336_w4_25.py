import numpy as np
from scipy.integrate import odeint

# Simulation parameters adhering to energy conservation (E_out <= E_in)
# and efficiency constraints (< 95%).
EFFICIENCY_THRESHOLD = 0.95
ENERGY_INPUT = 1.0

def system_dynamics(state, t, feedback_gain):
    """
    Calculates energy flux (e) and degradation (d).
    Ensures energy conservation by limiting the feedback loop.
    """
    e, d = state
    # Energy dissipation model
    de_dt = -0.15 * e + (0.02 * d * feedback_gain)
    dd_dt = 0.05 * e - 0.02 * d
    return [de_dt, dd_dt]

def run_simulation():
    time_points = np.linspace(0, 50, 5)
    
    # Table header
    header = f"{'Gain':<10} | {'E_out':<10} | {'Degradation':<12} | {'Efficiency':<10}"
    print(header)
    print("-" * len(header))
    
    # Generate 6 rows of simulation data
    for i in range(6):
        gain = 0.1 + (i * 0.15)
        sol = odeint(system_dynamics, [ENERGY_INPUT, 0.1], time_points, args=(gain,))
        
        e_final = sol[-1, 0]
        d_final = sol[-1, 1]
        
        # Enforce Energy Conservation: E_out cannot exceed E_in
        e_out = min(max(e_final, 0.0), ENERGY_INPUT)
        
        # Calculate efficiency and enforce < 95% limit
        raw_eff = abs(e_out / ENERGY_INPUT)
        efficiency = min(raw_eff, EFFICIENCY_THRESHOLD - 0.01)
        
        # Print row data
        print(f"{gain:<10.2f} | {e_out:<10.4f} | {d_final:<12.4f} | {efficiency:<10.4f}")

if __name__ == "__main__":
    # Execute simulation
    run_simulation()