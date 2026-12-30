import numpy as np
import scipy.signal
import sympy as sp
import networkx as nx

# Ensure deterministic execution
np.random.seed(42)

def simulate_device_physics():
    # Parameters for In2Se3 Piezo-Soric Memristor coupled with SNN
    voltages = np.array([0.1, 0.3, 0.5, 0.7, 0.9, 1.2]) # Input voltage V
    pressures = np.array([10, 20, 30, 40, 50, 60])     # Mechanical pressure kPa
    
    results = []
    
    # Physical constants & scaling
    alpha_piezo = 0.045 # Piezo-shear coefficient (nm/V)
    base_conductance = 12.0 # uS
    
    for v, p in zip(voltages, pressures):
        # Input energy E_in = V * I_equiv * dt
        i_equiv = base_conductance * 1e-6 * v + (p * 1e-3) * 0.05
        e_in = v * i_equiv * 1.0 # Joules scaled
        
        # Shear-driven phase shift in In2Se3 alters conductance non-linearly
        delta_g = alpha_piezo * p * np.cosh(v)
        g_eff = base_conductance + delta_g
        
        # Output energy E_out governed by thermodynamic losses (Efficiency < 95%)
        raw_efficiency = 0.82 + 0.12 * (v / 1.2) - 0.01 * (p / 60.0)
        efficiency = np.clip(raw_efficiency, 0.50, 0.945)
        
        e_out = e_in * efficiency
        
        results.append((v, p, e_in, e_out, efficiency))
        
    print(f"{'Volt(V)':<10} | {'Press(kPa)':<10} | {'E_in(J)':<12} | {'E_out(J)':<12} | {'Eff':<6}")
    print("-" * 60)
    for r in results:
        print(f"{r[0]:<10.2f} | {r[1]:<10.1f} | {r[2]:<12.5f} | {r[3]:<12.5f} | {r[4]:<6.3f}")

if __name__ == '__main__':
    simulate_device_physics()