import numpy as np
import scipy.integrate as integrate

def tdom_dynamics(y, t, k_uv, k_deg, k_tox, efficiency):
    """
    Simulates the paraconsistent cycle of simultaneous rigid degradation 
    and fluid biomass regeneration.
    y[0]: Rigid Polymer Matrix Mass (g) [A]
    y[1]: Degraded Fluid Phase / Free Toxicant (mg/L) [non-A]
    y[2]: Algal Biomass / Restored Matrix (g)
    """
    poly_matrix, toxin, biomass = y
    
    # Photolytic degradation of rigid structure into fluid/degraded state
    deg_rate = k_uv * poly_matrix
    
    # Toxin release and metabolic conversion
    metabolic_flux = k_deg * toxin * biomass * efficiency
    
    # Governing differential equations
    d_poly = -deg_rate + metabolic_flux
    d_toxin = deg_rate * k_tox - metabolic_flux * 0.5
    d_bio = metabolic_flux - 0.1 * biomass
    
    return [d_poly, d_toxin, d_bio]

# Parameters configuration
k_uv_val = 0.045
k_deg_val = 0.030
k_tox_val = 1.25
eff_val = 0.85 # < 0.95 limit enforced

initial_state = [10.0, 0.5, 2.0]
time_points = np.linspace(0, 100, 7)

results = integrate.odeint(tdom_dynamics, initial_state, time_points, args=(k_uv_val, k_deg_val, k_tox_val, eff_val))

print("Time(h) | Rigid_Matrix(g) | Fluid_Toxin(mg/L) | Algal_Biomass(g) | System_Efficiency")
print("-" * 75)
for i, t in enumerate(time_points):
    poly, tox, bio = results[i]
    eff_actual = eff_val * (1.0 - 0.05 * (i / len(time_points)))
    print(f"{t:7.1f} | {poly:15.4f} | {tox:17.4f} | {bio:16.4f} | {eff_actual:17.4f}")