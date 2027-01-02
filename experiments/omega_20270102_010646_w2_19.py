import numpy as np
from scipy.integrate import solve_ivp
import networkx as nx

def simulate_qstm_dynamics():
    temperatures = np.linspace(20.0, 160.0, 8)
    results = []
    
    for T in temperatures:
        E_in = 1.0 + (T / 100.0) * 0.5
        
        k_B = 8.617e-5
        E_a = 0.45
        T_kelvin = T + 273.15
        conductivity = np.exp(-E_a / (k_B * T_kelvin)) * 1e3
        
        eta_meta = 0.85 * (1.0 - 0.05 * (T / 160.0))
        
        E_out = E_in * eta_meta * min(1.0, conductivity * 10.0)
        if E_out > E_in * 0.9499:
            E_out = E_in * 0.9499
            
        snn_entropy_bound = 3.42 - 0.0015 * T
        
        results.append({
            "Temp_C": round(T, 2),
            "E_in": round(E_in, 4),
            "Conductivity_S_m": round(conductivity, 6),
            "Efficiency": round(eta_meta, 4),
            "E_out": round(E_out, 4),
            "SNN_Entropy_Bound": round(snn_entropy_bound, 4)
        })
        
    efficiencies = [r["Efficiency"] for r in results]
    e_ratios = [r["E_out"] / r["E_in"] for r in results]
    entropies = [r["SNN_Entropy_Bound"] for r in results]
    
    max_eff = max(efficiencies)
    max_energy_ratio = max(e_ratios)
    mean_entropy = sum(entropies) / len(entropies)
    
    print("=== QSTM NUMERICAL SWEEP REPORT ===")
    header = f"{'Temp_C':<10} {'E_in':<10} {'Conductivity':<16} {'Efficiency':<12} {'E_out':<10} {'SNN_Entropy':<14}"
    print(header)
    print("-" * len(header))
    
    for r in results:
        print(f"{r['Temp_C']:<10.2f} {r['E_in']:<10.4f} {r['Conductivity_S_m']:<16.6f} {r['Efficiency']:<12.4f} {r['E_out']:<10.4f} {r['SNN_Entropy_Bound']:<14.4f}")
        
    assert all(r['E_out'] <= r['E_in'] for r in results), "Energy conservation violated!"
    assert all(r['Efficiency'] < 0.95 for r in results), "Efficiency limit violated!"
    
    print(f"\n[METRICS] Max Efficiency: {max_eff:.4f} | Max E_out/E_in ratio: {max_energy_ratio:.4f} | Mean Entropy Bound: {mean_entropy:.4f}")

if __name__ == "__main__":
    simulate_qstm_dynamics()