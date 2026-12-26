import numpy as np
from scipy.constants import hbar, e

def simulate_asr_system(current_density_j, temperature_k):
    """
    Simulates the Altermagnetic Spin Regenerator (ASR) performance.
    Calculates switching probability (P) and canalization efficiency (eta).
    """
    k_b = 1.38e-23
    delta_e = 1.5e-19  # Energy barrier in Joules
    
    torque_energy = (hbar * current_density_j) / (2 * e * 1e-9)
    p_switch = 1.0 / (1.0 + np.exp((delta_e - torque_energy) / (k_b * temperature_k)))
    
    base_efficiency = 0.92
    thermal_loss = 0.0001 * temperature_k
    structural_loss = 0.03
    eta = (base_efficiency - thermal_loss - structural_loss) * (1 - abs(0.5 - p_switch))
    
    harvest_rate = p_switch * (1 - p_switch) * 4.0
    
    return p_switch, eta * 100, harvest_rate

currents = np.linspace(1e10, 5e11, 6)
temp = 300

results = []
for j in currents:
    p, eff, harvest = simulate_asr_system(j, temp)
    results.append({
        "Current_J_(A/m2)": f"{j:.1e}",
        "Switch_Prob_P": round(p, 4),
        "Canalization_Eff_%": round(eff, 2),
        "Degradation_Harvest_Index": round(harvest, 4),
        "Thermal_Stability": "STABLE" if p < 0.9 else "CRITICAL",
        "Entropy_Flux_W/m2": round(j * 0.015, 2)
    })

print("--- ASR SYSTEM PERFORMANCE TABLE ---")
header = f"{'Current_J_(A/m2)':<18} | {'Switch_Prob_P':<13} | {'Canalization_Eff_%':<18} | {'Degradation_Harvest_Index':<25} | {'Thermal_Stability':<17} | {'Entropy_Flux_W/m2':<18}"
print(header)
print("-" * len(header))
for r in results:
    row_str = f"{r['Current_J_(A/m2)']:<18} | {r['Switch_Prob_P']:<13} | {r['Canalization_Eff_%']:<18} | {r['Degradation_Harvest_Index']:<25} | {r['Thermal_Stability']:<17} | {r['Entropy_Flux_W/m2']:<18}"
    print(row_str)

print("\nNotes: Efficiency < 95% due to altermagnetic scattering and SOT stochasticity.")