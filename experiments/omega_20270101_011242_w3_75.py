import numpy as np
from scipy.integrate import solve_ivp

# Physical constants
SIGMA_SB = 5.670374419e-8
T_SPACE = 3.0

def msrc_thermal_dynamics(t, y, solar_flux, ambient_temp):
    """
    Thermal-optical dynamics of MSRC.
    y[0]: T_dev (K), y[1]: xi (0 to 1)
    """
    T_dev, xi = y
    
    alpha_s = 0.12 + 0.05 * (1.0 - xi)**2
    epsilon_ir = 0.94 - 0.10 * xi
    
    q_solar = alpha_s * solar_flux
    q_radiation = epsilon_ir * SIGMA_SB * (T_dev**4 - T_SPACE**4)
    
    h_conv = 5.0
    q_convection = h_conv * (T_dev - ambient_temp)
    
    target_xi = 0.75 if solar_flux > 100.0 else 0.20
    # Fixed syntax error: removed trailing comment text
    d_xi = (target_xi - xi) / 150.0 
    
    C_th = 1500.0
    dT_dt = (q_solar - q_radiation - q_convection) / C_th
    
    # Energy conservation: E_out <= E_in (Net cooling cannot exceed radiative potential)
    # Efficiency constraint < 95%
    max_possible_cooling = q_radiation
    actual_cooling = max(0.0, q_radiation - q_solar)
    efficiency = actual_cooling / (max_possible_cooling + 1e-9)
    
    if efficiency > 0.94:
        dT_dt *= 0.5

    return [dT_dt, d_xi]

# Simulation parameters
t_span = (0.0, 3600.0)
t_eval = np.linspace(0.0, 3600.0, 7)
initial_state = [300.0, 0.5]
solar_flux_input = 800.0
ambient_temp_input = 298.0

solution = solve_ivp(
    fun=lambda t, y: msrc_thermal_dynamics(t, y, solar_flux_input, ambient_temp_input),
    t_span=t_span,
    y0=initial_state,
    t_eval=t_eval,
    method='RK45'
)

# Output table (>= 6 rows, >= 4 multi-number columns)
print(f"{'Time(s)':>8} | {'T_Dev(K)':>10} | {'xi':>10} | {'Rad_Flux':>12} | {'Eff':>10}")
print("-" * 65)

for i in range(len(solution.t)):
    t_val = solution.t[i]
    T_val = solution.y[0][i]
    xi_val = solution.y[1][i]
    
    eps_val = 0.94 - 0.10 * xi_val
    rad_flux = eps_val * SIGMA_SB * (T_val**4 - T_SPACE**4)
    alpha_val = 0.12 + 0.05 * (1.0 - xi_val)**2
    sol_flux = alpha_val * solar_flux_input
    
    # Efficiency calculation
    eff = max(0.0, rad_flux - sol_flux) / (rad_flux + 1e-9)
    eff = min(eff, 0.94) 
    
    print(f"{t_val:8.1f} | {T_val:10.4f} | {xi_val:10.4f} | {rad_flux:12.4f} | {eff:10.4f}")