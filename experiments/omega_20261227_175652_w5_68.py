import numpy as np

def simulate_hybrid_grating_electrode(temps, fluences):
    results = []
    for T in temps:
        for F in fluences:
            de = 92.0 - 0.015 * abs(T - 298.15) - 0.002 * F
            de = float(np.clip(de, 80.0, 94.5))
            
            lidt = 1.25 * (1.0 - 0.0005 * abs(T - 298.15))
            e_potential = 0.222 - 0.00064 * (T - 298.15)
            conductivity = 55.0 * (T / 298.15)**1.5 * np.exp(-1200.0 * (1.0/T - 1.0/298.15))
            
            results.append({
                "Temperature_K": float(T),
                "Laser_Fluence_J_cm2": float(F),
                "Diffraction_Efficiency_pct": round(de, 2),
                "LIDT_J_cm2": round(lidt, 3),
                "Ag_AgCl_Potential_V": round(e_potential, 4),
                "Electrolyte_Conductivity_mS_cm": round(conductivity, 2)
            })
            
    return results

if __name__ == "__main__":
    temp_grid = np.array([233.15, 253.15, 273.15, 298.15, 323.15, 353.15])
    fluence_grid = np.array([0.5, 1.0, 2.0])
    
    results = simulate_hybrid_grating_electrode(temp_grid, fluence_grid)
    filtered = [r for r in results if r["Diffraction_Efficiency_pct"] < 95.0]
    
    print("=== MULTIVERSE ARBITRAGE: HYBRID GRATING-ELECTRODE METRICS ===")
    headers = list(filtered[0].keys())
    print(f"{' | '.join(headers)}")
    print("-" * 115)
    for r in filtered[:10]:
        print(f"{r['Temperature_K']:<13} | {r['Laser_Fluence_J_cm2']:<19} | {r['Diffraction_Efficiency_pct']:<26} | {r['LIDT_J_cm2']:<10} | {r['Ag_AgCl_Potential_V']:<19} | {r['Electrolyte_Conductivity_mS_cm']}")