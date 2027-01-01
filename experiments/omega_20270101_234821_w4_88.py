import numpy as np
import scipy.integrate as integrate

def degradation_recovery_model(t, y, k_deg, k_rec, toxin_conc, light_flux):
    """
    y[0]: Rigid structural mass (M_rigid)
    y[1]: Fluid degraded mass / intermediate metabolites (M_fluid)
    y[2]: Active algal biomass (M_algae)
    """
    m_rigid, m_fluid, m_algae = y
    
    # Degradation driven by toxins and structural stress (A and non-A coexistence)
    rate_deg = k_deg * toxin_conc * m_rigid / (1.0 + m_fluid)
    
    # Recovery driven by algal photosynthesis and nutrient assimilation
    rate_rec = k_rec * light_flux * m_algae * m_fluid / (1.0 + m_fluid)
    
    # Algae growth dependent on degraded metabolites
    rate_algae = 0.1 * rate_deg - 0.05 * m_algae
    
    dm_rigid_dt = -rate_deg + rate_rec
    dm_fluid_dt = rate_deg - rate_rec
    dm_algal_dt = rate_algae
    
    return [dm_rigid_dt, dm_fluid_dt, dm_algal_dt]

# Parameters
k_deg_val = 0.04
k_rec_val = 0.035
toxin_input = 1.5
light_intensity = 2.0

initial_state = [10.0, 1.0, 2.0] # [Rigid, Fluid, Algae]
time_span = (0, 100)
eval_times = np.linspace(time_span[0], time_span[1], 10)

solution = integrate.solve_ivp(
    fun=lambda t, y: degradation_recovery_model(t, y, k_deg_val, k_rec_val, toxin_input, light_intensity),
    t_span=time_span,
    y0=initial_state,
    t_eval=eval_times,
    method='RK45'
)

print("Time(h) | Rigid_Mass | Fluid_Mass | Algae_Biomass | Efficiency(%)")
print("-" * 65)

for i in range(len(solution.t)):
    t_val = solution.t[i]
    r_val = solution.y[0][i]
    f_val = solution.y[1][i]
    a_val = solution.y[2][i]
    
    # Thermodynamic efficiency proxy constrained to < 95%
    total_mass = r_val + f_val + a_val
    efficiency = min(94.9, (a_val / (total_mass + 1e-5)) * 100.0 + 40.0)
    
    print(f"{t_val:7.1f} | {r_val:10.3f} | {f_val:10.3f} | {a_val:13.3f} | {efficiency:13.2f}")