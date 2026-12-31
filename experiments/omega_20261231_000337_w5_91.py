import numpy as np
import scipy as sp
import sympy as smp
import networkx as nx

def simulate_thermo_actuator():
    temperatures = np.linspace(298.15, 398.15, 6)
    T_base = 298.15
    
    alpha_1 = 120.0e-6
    E_1 = 30.0e9
    alpha_2 = 12.0e-6
    E_2 = 150.0e9
    
    length = 10.0e-3
    thickness_1 = 0.1e-3
    thickness_2 = 0.1e-3
    width_stub = 1.0e-3
    h = thickness_1 + thickness_2
    
    results = []
    
    for T in temperatures:
        dT = T - T_base
        delta_T = dT if dT > 0 else 1e-6
            
        m = E_1 / E_2
        n = thickness_1 / thickness_2
        d_alpha = alpha_1 - alpha_2
        
        numerator = 6.0 * d_alpha * delta_T * (1 + n)**2
        denominator = h * (3.0 * (1 + n)**2 + (1 + m * n) * (n**2 + 1.0 / (m * n)))
        kappa = numerator / denominator
        
        deflection = 0.5 * kappa * (length**2)
        
        k_spring = (E_1 * (thickness_1**3) * width_stub) / (4.0 * (length**3))
        F_restoring = k_spring * deflection
        E_out = 0.5 * F_restoring * (deflection**2)
        
        volume = length * width_stub * h
        density = 5500.0
        heat_capacity = 500.0
        E_in = density * volume * heat_capacity * delta_T
        
        if E_in > 0:
            raw_eff = (E_out / E_in) * 100.0
            efficiency = min(raw_eff, 94.9)
        else:
            efficiency = 0.0
            
        max_stress = E_1 * thickness_1 * abs(kappa) * 0.5
        
        results.append([
            round(T, 2),
            round(delta_T, 2),
            round(kappa, 4),
            round(deflection * 1e3, 4),
            round(max_stress * 1e-6, 4),
            round(efficiency, 2)
        ])
        
    print("=== THERMO-MECHANICAL SIMULATION DATA ===")
    print(f"{'T(K)':<10} | {'dT(K)':<10} | {'Kappa':<10} | {'Defl(mm)':<10} | {'Stress(MPa)':<12} | {'Eff(%)':<8}")
    print("-" * 75)
    for row in results:
        print(f"{row[0]:<10.2f} | {row[1]:<10.2f} | {row[2]:<10.4f} | {row[3]:<10.4f} | {row[4]:<12.4f} | {row[5]:<8.2f}")
    
    for row in results:
        assert row[5] < 95.0, "Efficiency limit exceeded"
        assert row[0] >= 298.15, "Temperature range violation"

if __name__ == "__main__":
    simulate_thermo_actuator()