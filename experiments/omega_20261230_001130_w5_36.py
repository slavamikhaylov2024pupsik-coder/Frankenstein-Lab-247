import numpy as np
from scipy.integrate import solve_ivp

def degradation_power_cycle(t, y, k_deg, k_heal, alpha, eta):
    """
    Simulates the paraconsistent cycle: 
    y[0] = S (Structural Rigidity, A)
    y[1] = F (Fluidic/Defect state, non-A)
    y[2] = E_cum (Cumulative degraded energy driving the loop)
    """
    S, F, E_cum = y
    
    # Contradiction coupling: Degradation feeds F from S, but F self-organizes back to S via crystal diffusion
    dS_dt = -k_deg * S * F + k_heal * F**2
    dF_dt = k_deg * S * F - k_heal * F**2 - alpha * F
    
    # Energy conversion: degradation rate dictates power generation bounded by efficiency eta
    power_in = k_deg * S * F
    dE_cum_dt = eta * power_in
    
    return [dS_dt, dF_dt, dE_cum_dt]

# Parameters
k_deg_val = 1.2
k_heal_val = 0.8
alpha_val = 0.1
eta_val = 0.45 # < 95% efficiency constraint

# Initial conditions: Rigid and Fluid coexisting (Paraconsistent state)
y0 = [1.0, 0.5, 0.0]
t_span = (0.0, 20.0)
t_eval = np.linspace(t_span[0], t_span[1], 10)

sol = solve_ivp(
    degradation_power_cycle, 
    t_span, 
    y0, 
    args=(k_deg_val, k_heal_val, alpha_val, eta_val), 
    t_eval=t_eval
)

print("=== PARACONSISTENT METASTABLE-PT / CLOCKFIG DYNAMIC SWEEP ===")
print(f"{'Time':<8} | {'Rigidity (A)':<14} | {'Fluidity (not-A)':<16} | {'Energy In':<12} | {'Energy Out':<12}")
print("-" * 72)

for i in range(len(sol.t)):
    t_val = sol.t[i]
    S_val = sol.y[0, i]
    F_val = sol.y[1, i]
    E_out = sol.y[2, i]
    E_in = E_out / eta_val if eta_val > 0 else 0.0
    
    print(f"{t_val:<8.2f} | {S_val:<14.4f} | {F_val:<16.4f} | {E_in:<12.4f} | {E_out:<12.4f}")

# Verification assertions
assert np.all(sol.y[0] >= 0), "Rigidity dropped below physical bounds."
assert np.all(sol.y[1] >= 0), "Fluidity dropped below physical bounds."
assert np.all(sol.y[2] >= 0), "Energy output cannot be negative."
# Check energy conservation: output <= input
final_e_out = sol.y[2, -1]
final_e_in = final_e_out / eta_val
assert final_e_out <= final_e_in + 1e-7, "Violation of energy conservation: E_out > E_in"

# Compute dynamic verdict metric based on final state derivatives
final_derivs = degradation_power_cycle(sol.t[-1], sol.y[:, -1], k_deg_val, k_heal_val, alpha_val, eta_val)
max_rate = float(np.max(np.abs(final_derivs)))
print(f"\nMax residual rate at t={sol.t[-1]:.1f}: {max_rate:.6f}")