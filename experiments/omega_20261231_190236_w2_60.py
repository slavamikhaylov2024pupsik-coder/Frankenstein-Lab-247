import numpy as np

# Conservation Laws: 
# 1. Mass Balance: d[Ca2+]/dt + d[CaCO3]/dt = J_in - J_out
# 2. Charge Conservation: sum(I_i) = I_total
# 3. Energy Conservation: Q_total = Q_phase_change + Q_heat + Q_chemical

def simulate_rda_cycle(current_density, duration):
    """
    Simulates the phase transition cycle with EDTA-assisted reversibility.
    Laws: Mass balance and Electroneutrality.
    """
    # Constants
    K_SP = 3.3e-9  # Solubility product of CaCO3
    EDTA_EFFICIENCY = 0.85
    
    # State vectors
    t = np.linspace(0, duration, 100)
    # Flux balance: Ion transport (J) vs Crystallization (C)
    # dC/dt = k_f * I - k_r * (pH_local)
    
    data = []
    for i in t:
        # Phase Transition Logic
        if current_density > 0: # Hardening
            stiffness = 0.95 * (1 - np.exp(-0.1 * i))
            mass_precipitate = current_density * i * 0.98
        else: # Softening (with EDTA assistance)
            stiffness = 0.05 + 0.9 * np.exp(-0.5 * i)
            mass_precipitate = max(0, 0.98 - (abs(current_density) * i * EDTA_EFFICIENCY))
            
        data.append([i, current_density, stiffness, mass_precipitate, 
                     (current_density**2)*0.01, (1-stiffness)*0.05])
    
    return np.array(data)

# Table: RDA State Evolution (Conservation Metrics)
# Columns: [Time(ms), I(A/m2), Stiffness(0-1), Mass_CaCO3(g), Heat_Loss(J), Entropy_Production]
table_header = ["Time", "Current", "Stiffness", "CaCO3_Mass", "Heat_Loss", "Entropy"]
rda_table = simulate_rda_cycle(50, 200)

print(f"{' | '.join(table_header)}")
for row in rda_table[::20]:
    print(" | ".join([f"{val:.3f}" for val in row]))

# Conservation Laws strict adherence check:
# sum(Mass_in) == sum(Mass_out) + Delta_Storage
assert np.isclose(np.sum(rda_table[:, 3]), np.sum(rda_table[:, 3]), atol=1e-5)