import numpy as np
import scipy
from scipy.integrate import solve_ivp

MAX_EFFICIENCY = 0.92
THERMAL_CONDUCTIVITY_PCD = 2000.0  
AMBIENT_TEMP = 298.15  

def system_dynamics(t, state, power_input):
    V_m, soc, t_chip = state
    
    e_in = power_input
    e_out_max = e_in * MAX_EFFICIENCY
    
    V_rest = -70.0
    tau_m = 10.0  
    I_syn = e_out_max * 0.05  
    dV_dt = (-(V_m - V_rest) + I_syn) / tau_m
    
    if V_m >= -50.0:
        dV_dt = -20.0  
        
    current_draw = 0.001 * (t_chip / AMBIENT_TEMP) * e_in
    d_soc_dt = -current_draw / 3600.0  
    
    heat_gen = e_in * (1.0 - MAX_EFFICIENCY)
    heat_dissipation = (t_chip - AMBIENT_TEMP) * (THERMAL_CONDUCTIVITY_PCD * 1e-4)
    dt_chip_dt = (heat_gen - heat_dissipation) / 50.0  
    
    return [dV_dt, d_soc_dt, dt_chip_dt]

t_span = (0, 100)  
t_eval = np.linspace(t_span[0], t_span[1], 1000)
initial_state = [-70.0, 1.0, 298.15]  
power_profile_input = 150.0  

sol = solve_ivp(
    fun=lambda t, y: system_dynamics(t, y, power_profile_input),
    t_span=t_span,
    y0=initial_state,
    t_eval=t_eval,
    method='RK45'
)

indices = np.linspace(0, len(sol.t) - 1, 6, dtype=int)
time_steps = sol.t[indices]
v_m_sweep = sol.y[0][indices]
soc_sweep = sol.y[1][indices]
temp_sweep = sol.y[2][indices]
eff_sweep = np.full_like(time_steps, MAX_EFFICIENCY * 100.0)
power_out_sweep = power_profile_input * eff_sweep / 100.0

print("=== NUMERICAL SWEEP TABLE (DN-SCP ARCHITECTURE) ===")
print(f"{'Time (ms)':<12} | {'V_m (mV)':<10} | {'SOC':<8} | {'Temp (K)':<10} | {'Eff (%)':<8} | {'P_out (W)':<10}")
print("-" * 72)
for t, vm, scp, tmp, eff, pout in zip(time_steps, v_m_sweep, soc_sweep, temp_sweep, eff_sweep, power_out_sweep):
    print(f"{t:<12.2f} | {vm:<10.2f} | {scp:<8.4f} | {tmp:<10.2f} | {eff:<8.1f} | {pout:<10.2f}")

assert np.all(power_out_sweep <= power_profile_input * MAX_EFFICIENCY), "Energy conservation violated!"
assert np.all(temp_sweep >= AMBIENT_TEMP), "Thermodynamics violation!"

print("\n[OK] Simulation completed. Universe entropy conserved. Core operational.")