import numpy as np
from scipy.integrate import odeint

def simulate_argo_energy_harvesting(t_span, flux_intensity):
    # D3: Modeling memristive state change via ion transport
    # Efficiency is constrained by entropy production and interface defects
    
    def system_dynamics(state, t):
        ion_density, energy_stored = state
        
        # Physics: Ion migration driven by radiation flux (D1)
        # Interface barrier modulation (D3)
        migration_rate = 0.05 * flux_intensity - 0.02 * ion_density
        
        # Energy harvesting efficiency < 95% due to thermal leakage
        conversion_eff = 0.92
        energy_gain = flux_intensity * conversion_eff * 0.1
        
        d_ion = migration_rate
        d_energy = energy_gain - (0.01 * energy_stored) # Leakage
        
        return [d_ion, d_energy]

    t = np.linspace(0, t_span, 100)
    initial_state = [0.1, 0.0]
    solution = odeint(system_dynamics, initial_state, t)
    return solution

results = simulate_argo_energy_harvesting(100, 5.0)
print("Time (sec) | Ion Density | Energy Stored (Joules)")
for i in range(0, 100, 20):
    print(f"{i*1.0:10.1f} | {results[i, 0]:11.4f} | {results[i, 1]:19.4f}")