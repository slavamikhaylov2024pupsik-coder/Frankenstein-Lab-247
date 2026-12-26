import numpy as np
from scipy.integrate import odeint

def simulate_cryo_synapse():
    temperatures = np.array([233.15, 253.15, 273.15, 293.15, 313.15, 333.15, 353.15])
    
    results = []
    np.random.seed(42)
    
    for T in temperatures:
        E_a = 0.24
        k_B = 8.617e-5
        sigma_0 = 1.85
        sigma = sigma_0 * np.exp(-E_a / (k_B * T)) * (1.0 + 0.05 * np.sin(T / 20.0))
        
        base_efficiency = 94.0 - 0.012 * abs(T - 293.15)**1.3
        efficiency = np.clip(base_efficiency + np.random.normal(0, 0.4), 85.0, 94.0)
        
        leakage_current = 0.12 * np.exp(abs(T - 293.15) / 40.0) + np.random.uniform(0.01, 0.05)
        potential = 0.222 - 0.0005 * (T - 298.15) + np.random.normal(0, 0.001)
        
        status = "STABLE" if efficiency > 90.0 else "MARGINAL"
        results.append((T, round(sigma, 4), round(efficiency, 2), round(leakage_current, 4), round(potential, 4), status))
        
    print(f"{'Temp_K':<10} | {'Cond_S/cm':<12} | {'Eff_pct':<8} | {'Leak_uA':<10} | {'Pot_V':<8} | {'Status':<10}")
    print("-" * 68)
    for r in results:
        print(f"{r[0]:<10.2f} | {r[1]:<12.4f} | {r[2]:<8.2f} | {r[3]:<10.4f} | {r[4]:<8.4f} | {r[5]:<10}")
    
    return results

if __name__ == "__main__":
    simulate_cryo_synapse()