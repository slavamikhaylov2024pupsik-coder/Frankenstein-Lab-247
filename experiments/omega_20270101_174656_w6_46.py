import numpy as np
from scipy.integrate import odeint

# Constants & Constraints
EFFICIENCY = 0.92
INPUT_POWER = 100.0  # mW
TIME_STEPS = 6

def neural_dynamics(v, t, i_ext):
    """Differential equation for membrane potential: dv/dt = -(v - v_rest) + I"""
    v_rest = 0.0
    tau = 20.0
    return (-(v - v_rest) + i_ext) / tau

def simulate_qnas_dynamics():
    results = []
    t = np.linspace(0, 1, 10)
    
    for i in range(TIME_STEPS):
        # Energy arbitrage simulation
        drift = np.random.normal(0, 0.05)
        p_in = INPUT_POWER
        
        # Ensure energy conservation: P_out <= P_in * EFFICIENCY
        p_out = (p_in * EFFICIENCY) - (abs(drift) * 5.0)
        
        # Solve neural state using scipy
        v_sol = odeint(neural_dynamics, 0.0, t, args=(p_out/100.0,))
        v_mem = v_sol[-1][0]
        
        results.append([i, float(p_in), float(p_out), float(drift), float(v_mem)])
        
    return results

# Execute simulation
data = simulate_qnas_dynamics()

# Output formatting
print(f"{'Step':<5} | {'P_in':<9} | {'P_out':<10} | {'Drift':<8} | {'V_mem':<8}")
print("-" * 55)
for row in data:
    print(f"{row[0]:<5d} | {row[1]:<9.2f} | {row[2]:<10.2f} | {row[3]:<8.4f} | {row[4]:<8.4f}")

# Validation checks
for r in data:
    # Energy conservation: P_out <= P_in
    assert r[2] <= r[1], "Energy conservation violation"
    # Efficiency constraint: P_out/P_in <= 0.92
    assert (r[2] / r[1]) <= EFFICIENCY, "Efficiency threshold exceeded"

# Final verification print
print("-" * 55)
print("Simulation complete. System state within operational parameters.")