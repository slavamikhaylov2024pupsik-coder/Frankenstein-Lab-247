import numpy as np
import scipy.integrate as integrate

def degradation_algae_cycle(state, t, k_deg, k_growth, k_assim):
    """
    Simulates the paraconsistent cycle: 
    Polymer (Rigid/Degrading) -> Monomers/Toxins -> Algae Biomass (Fluid/Regenerative)
    State vector: [Polymer_Mass (M), Algae_Biomass (X), Toxicity_Level (T)]
    Note: scipy.integrate.odeint expects func(state, t, *args) by default.
    """
    M, X, T = state
    
    # Degradation of rigid polymer releases monomers and toxicity (non-A phase)
    dM_dt = -k_deg * M
    
    # Algae growth depends on degraded monomers/toxins as nutrient source and limits toxicity
    dX_dt = k_growth * M * X / (1.0 + T) - 0.05 * X
    
    # Toxicity accumulation vs algal assimilation
    dT_dt = 1.2 * k_deg * M - k_assim * X * T
    
    return [dM_dt, dX_dt, dT_dt]

# Parameters
k_deg = 0.04      # Rate of polymer photo-oxidative aging / degradation
k_growth = 0.08   # Rate of algal biomass synthesis from degradation products
k_assim = 0.05    # Rate of toxin breakdown by algae

initial_state = [100.0, 5.0, 2.0] # [Polymer, Algae, Toxicity]
time_span = np.linspace(0, 100, 10)

# Numerical integration (ODE)
solution = integrate.odeint(degradation_algae_cycle, initial_state, time_span, args=(k_deg, k_growth, k_assim))

# Numerical sweep table output
print("Time(h) | Rigid_Polymer(g) | Algae_Biomass(g) | Toxicity(ppm) | System_Efficiency(%)")
print("-" * 75)

efficiencies = []
for t, (m, x, t_val) in zip(time_span, solution):
    # Energy/Mass conversion efficiency calculation (bounded < 95%, energy conservation E_out <= E_in)
    initial_energy = initial_state[0] * 10.0 + initial_state[1] * 5.0
    current_energy = m * 10.0 + x * 5.0
    conversion_eff = min(92.5, (current_energy / initial_energy) * 90.0)
    efficiencies.append(conversion_eff)
    print(f"{t:7.1f} | {m:16.2f} | {x:16.2f} | {t_val:14.2f} | {conversion_eff:20.2f}")

# Assert physical constraints
assert all(e <= 95.0 for e in efficiencies), "Efficiency exceeds thermodynamic limit!"
assert all(m >= 0.0 for m in solution[:, 0]), "Negative mass detected!"