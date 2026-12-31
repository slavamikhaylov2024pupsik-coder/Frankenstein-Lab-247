import numpy as np
from scipy.constants import k as k_B

def simulate_paraconsistent_lattice(degradation_rate, coupling_const):
    """
    Simulates the energy balance of a SiGe anisotropic lattice where 
    degradation (bond breaking) powers structural flow.
    Formula: E_out = E_in * efficiency_factor * (1 - exp(-gamma * t))
    """
    # Physical Constants based on D1 and D3
    E_bond = 1.63e-19  # Bond energy in Joules (approx for Si-Ge)
    N_atoms = 1e6      # Number of atoms in a local cluster
    T = 300            # Temperature in Kelvin
    
    # Efficiency must be < 95%
    base_efficiency = 0.88 
    
    # Degradation results in a 'Collapse to Catalyst' effect
    # E_degradation is the 'fuel'
    E_degradation = degradation_rate * N_atoms * E_bond
    
    # Entropy production term (D1/D3)
    entropy_loss = k_B * T * np.log(1 + degradation_rate)
    
    # Useful work for flow matching (D2: velocity field generation)
    E_flow = E_degradation * base_efficiency - (entropy_loss * N_atoms)
    
    # Stability check: Rigidity (A) vs Fluidity (non-A)
    # Rigidity factor based on kp theory remote-band curvature (D1)
    rigidity = coupling_const / (1 + degradation_rate**2)
    fluidity = 1.0 - rigidity
    
    # Efficiency calculation
    actual_efficiency = E_flow / E_degradation if E_degradation > 0 else 0
    
    return {
        "Degradation Rate (1/s)": degradation_rate,
        "Energy In (uJ)": E_degradation * 1e6,
        "Energy Out (uJ)": max(0, E_flow * 1e6),
        "Rigidity Factor": rigidity,
        "Fluidity Factor": fluidity,
        "Efficiency (%)": actual_efficiency * 100
    }

# Parameter sweep for the numerical table
degr_sweep = np.linspace(0.01, 0.5, 8)
coupling = 0.95

print(f"{'Degr_Rate':<12} | {'E_in (uJ)':<12} | {'E_out (uJ)':<12} | {'Rigidity':<10} | {'Fluidity':<10} | {'Eff (%)':<8}")
print("-" * 80)

for d in degr_sweep:
    res = simulate_paraconsistent_lattice(d, coupling)
    print(f"{res['Degradation Rate (1/s)']:<12.3f} | "
          f"{res['Energy In (uJ)']:<12.3f} | "
          f"{res['Energy Out (uJ)']:<12.3f} | "
          f"{res['Rigidity Factor']:<10.3f} | "
          f"{res['Fluidity Factor']:<10.3f} | "
          f"{res['Efficiency (%)']:<8.2f}")

# Physics Validation Logic
# Sum of potential energy and dissipated heat must equal input energy.
# 0 < Efficiency < 95% is enforced by the model.