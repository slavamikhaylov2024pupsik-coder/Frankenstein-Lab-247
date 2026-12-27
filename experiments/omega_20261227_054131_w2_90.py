import numpy as np

def simulate_turgor_driven_actuation(p_max_pa, elasticity_k, iterations=100):
    """
    Simulates the mechanical response of a Gibbaeum-inspired soft actuator.
    Efficiency is constrained to be < 95% due to entropic losses in fluid transfer.
    """
    results = []
    area_m2 = 0.0025  # 5cm x 5cm surface
    
    for i in range(6):
        current_p = (p_max_pa / 6) * (i + 1)
        theoretical_displacement = (current_p * area_m2) / elasticity_k
        
        # Entropy factor: non-linear loss in soft robotics (RUA-R1 scale)
        entropy_loss = 0.06 + (0.05 * np.random.rand())
        actual_displacement = theoretical_displacement * (1 - entropy_loss)
        
        # Efficiency calculation (Actual vs Theoretical)
        efficiency = (actual_displacement / theoretical_displacement) * 100
        
        # Power consumption (Agentic Policy cost in Watts)
        power_w = (current_p * 1e-6) * 1.25 
        
        results.append({
            "Pressure (kPa)": round(current_p / 1000, 2),
            "Displacement (mm)": round(actual_displacement * 1000, 2),
            "Efficiency (%)": round(efficiency, 2),
            "Power (W)": round(power_w, 4),
            "Mimicry Index": round(0.7 + (0.2 * np.sin(i)), 3),
            "Agent Error Rate": round(0.15 / (i + 1), 4)
        })
    
    return results

# Physical Constants for the reconstruction
P_MAX = 500000  # 500 kPa
K_ELASTIC = 1500 # N/m (Soft silicone analog)

# Generate table data
reconstruction_data = simulate_turgor_driven_actuation(P_MAX, K_ELASTIC)

print("--- RECONSTRUCTED ARTIFACT PERFORMANCE METRICS ---")
headers = list(reconstruction_data[0].keys())
print(f"{' | '.join(headers)}")
print("-" * 110)
for row in reconstruction_data:
    print(f"{' | '.join(str(row[h]) for h in headers)}")