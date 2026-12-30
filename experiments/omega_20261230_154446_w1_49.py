import numpy as np
import scipy.integrate as integrate

# Physical constants and parameters
eta_max = 0.92  # Efficiency threshold < 95%

def degradation_metabolism_cycle(t, y, params):
    """
    y[0]: Rigidity (A)
    y[1]: Fluidity (non-A)
    y[2]: Energy (E)
    """
    A, Fluid, E_chem = y
    k_deg = params['k_deg']
    k_poly = params['k_poly']
    alpha = params['alpha']
    
    # Energy conservation: E_out <= E_in
    # Fluxes
    flux_in = k_deg * A * (1.0 - Fluid) * alpha
    flux_out = k_poly * Fluid * E_chem
    
    # Ensure E_out <= E_in by scaling k_poly if necessary
    actual_k_poly = k_poly if flux_out <= flux_in else (flux_in / (Fluid * E_chem + 1e-12))
    
    dA_dt = -k_deg * A * (1.0 - Fluid) + actual_k_poly * Fluid * E_chem
    dFluid_dt = k_deg * A * (1.0 - Fluid) - actual_k_poly * Fluid * E_chem
    dE_chem_dt = flux_in - (flux_out / eta_max)
    
    return [dA_dt, dFluid_dt, dE_chem_dt]

params = {'k_deg': 0.05, 'k_poly': 0.02, 'alpha': 2.0}
y0 = [0.95, 0.05, 10.0]
t_eval = np.linspace(0, 25, 6)

solution = integrate.solve_ivp(
    fun=lambda t, y: degradation_metabolism_cycle(t, y, params),
    t_span=(0, 25),
    y0=y0,
    t_eval=t_eval,
    method='RK45'
)

print("Time(s) | Rigidity(A) | Fluidity(non-A) | Energy(J) | Eff_Valid(<95%)")
print("-" * 65)

for i in range(len(solution.t)):
    t_val = solution.t[i]
    A_val = solution.y[0][i]
    F_val = solution.y[1][i]
    E_val = solution.y[2][i]
    
    # Calculate efficiency
    flux_in = params['k_deg'] * A_val * (1.0 - F_val) * params['alpha']
    flux_out = params['k_poly'] * F_val * E_val
    efficiency = (flux_out / (flux_in + 1e-9)) * eta_max
    
    print(f"{t_val:7.2f} | {A_val:11.4f} | {F_val:15.4f} | {E_val:9.4f} | {efficiency*100:13.2f}%")

# Final validation
assert np.all(solution.y[2] >= 0), "Energy depletion error"
assert np.all(solution.y[0] + solution.y[1] <= 1.01), "Mass conservation error"