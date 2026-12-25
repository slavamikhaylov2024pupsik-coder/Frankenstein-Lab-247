import numpy as np

def simulate_cm_skin_performance():
    # Constants for FePSe3 phase transition logic
    T_transition = 120.0
    emissivity_low = 0.15
    emissivity_high = 0.85
    
    # Simulate temperature gradient across 100 cycles
    temps = np.linspace(80, 160, 100)
    
    # Efficiency calculation (thermodynamic constraint < 95%)
    # Entropy production reduces efficiency in phase state switching
    efficiency_limit = 0.92
    
    def get_emissivity(t):
        # Sigmoid transition based on Néel phase shift
        midpoint = T_transition
        steepness = 0.5
        return emissivity_low + (emissivity_high - emissivity_low) / (1 + np.exp(-steepness * (t - midpoint)))

    results = []
    for t in temps:
        e_val = get_emissivity(t)
        # Energy conservation check
        power_dissipated = e_val * 5.67e-8 * (t**4) * efficiency_limit
        results.append((t, e_val, power_dissipated))

    print("Temperature(K) | Emissivity | PowerDissipated(W/m2)")
    for r in results[::10]:
        print(f"{r[0]:.1f}          | {r[1]:.3f}      | {r[2]:.2f}")

simulate_cm_skin_performance()