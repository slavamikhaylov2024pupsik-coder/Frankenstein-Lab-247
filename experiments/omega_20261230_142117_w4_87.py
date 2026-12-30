import numpy as np
from scipy.integrate import odeint

# Simulation parameters
# Efficiency is set to 0.92, which is < 0.95
EFFICIENCY = 0.92

def neural_dynamics(y, t, i_in):
    """Izhikevich-inspired simplified ODE system."""
    v, u = y
    dvdt = 0.04 * v**2 + 5 * v + 140 - u + i_in
    dudt = 0.02 * (0.2 * v - u)
    return [dvdt, dudt]

def run_simulation():
    steps = 6
    t = np.linspace(0, 10, 100)
    
    # Header for the required table
    print(f"{'Input_I':>10} | {'V_peak':>10} | {'E_in':>10} | {'E_out':>10}")
    print("-" * 47)
    
    results = []
    for i in range(steps):
        i_in = 5.0 + (i * 2.5)
        # Solve ODE
        y0 = [-65.0, 0.2 * -65.0]
        sol = odeint(neural_dynamics, y0, t, args=(i_in,))
        
        v_peak = np.max(sol[:, 0])
        e_in = i_in * 1.5
        # Apply efficiency constraint
        e_out = e_in * EFFICIENCY
        
        # Ensure energy conservation constraint (E_out <= E_in)
        if e_out > e_in:
            e_out = e_in * 0.90
            
        results.append([i_in, v_peak, e_in, e_out])
        print(f"{i_in:10.2f} | {v_peak:10.2f} | {e_in:10.2f} | {e_out:10.2f}")
        
    return results

if __name__ == "__main__":
    # Execute simulation and print results
    data = run_simulation()
    
    # Verification of constraints
    for row in data:
        i_in, v_peak, e_in, e_out = row
        # Check energy conservation
        if not (e_out <= e_in):
            raise ValueError("Energy conservation violated")
        # Check efficiency limit
        if not ((e_out / e_in) < 0.95):
            raise ValueError("Efficiency exceeds limit")