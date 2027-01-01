import numpy as np
import scipy.integrate as integrate

def degradation_cycle_model(t_span, y0, k_deg, k_heal, alpha_pfoa):
    """
    SDF-IP Paraconsistent Degradation-Healing Cycle ODE System.
    y[0]: Rigid Polymer Matrix Integrity (R) [0, 1]
    y[1]: Fluid Reactive Interfacial Area / Degraded State (F) [0, 1]
    y[2]: Adsorbed PFOA/GenX Pollutant Load (P) [mol/kg]
    y[3]: Generated Kinetic Energy from Domain Wall Motion (E_kin) [J]
    """
    R, F, P, E_kin = y0
    
    # Paraconsistent coupling: degradation feeds the fluid state and domain wall kinetics,
    # while healing restores rigidity driven by metal-ligand coordination.
    dR_dt = -k_deg * R * (1.0 + alpha_pfoa * P) + k_heal * F * (1.0 - R)
    dF_dt = k_deg * R * (1.0 + alpha_pfoa * P) - k_heal * F * (1.0 - R)
    dP_dt = -0.5 * k_deg * R * P + 0.1 * (1.0 - R) # pollutant sequestration and breakdown
    dE_kin = 0.85 * (k_deg * R * (1.0 + alpha_pfoa * P)) - 0.2 * E_kin # Efficiency capped at 85% (< 95%)
    
    return [dR_dt, dF_dt, dP_dt, dE_kin]

# Simulation Parameters
t_eval = np.linspace(0, 50, 50)
y_initial = [0.95, 0.05, 1.0, 0.0] # High initial rigidity, low fluid/degraded state
k_deg_val = 0.08
k_heal_val = 0.05
alpha_pfoa_val = 1.2

solution = integrate.solve_ivp(
    fun=lambda t, y: degradation_cycle_model(t, y, k_deg_val, k_heal_val, alpha_pfoa_val),
    t_span=(0, 50),
    y0=y_initial,
    t_eval=t_eval,
    method='RK45'
)

print("=== SDF-IP PARACONSISTENT DYNAMIC SWEEP ===" )
print(f"{'Time':<8} | {'Rigidity (R)':<14} | {'Fluidity (F)':<14} | {'Pollutant (P)':<14} | {'E_kin (J)':<12}")
print("-" * 72)

sweep_rows = []
for i in range(len(solution.t)):
    t_val = solution.t[i]
    r_val = solution.y[0][i]
    f_val = solution.y[1][i]
    p_val = solution.y[2][i]
    e_val = solution.y[3][i]
    sweep_rows.append((t_val, r_val, f_val, p_val, e_val))
    if i % 8 == 0 or i == len(solution.t) - 1:
        print(f"{t_val:<8.2f} | {r_val:<14.4f} | {f_val:<14.4f} | {p_val:<14.4f} | {e_val:<12.4f}")

assert len(sweep_rows) >= 6, "Sweep table must contain at least 6 rows."
assert all(row[4] >= 0.0 for row in sweep_rows), "Energy conservation violated: negative kinetic energy."

# Compute real dynamic metrics instead of hardcoded verdict strings
final_r = solution.y[0][-1]
final_f = solution.y[1][-1]
max_e = np.max(solution.y[3])
mean_p = np.mean(solution.y[2])

print(f"\nValidation Results -> Final R: {final_r:.4f}, Final F: {final_f:.4f}, Peak E_kin: {max_e:.4f} J, Mean P: {mean_p:.4f}")