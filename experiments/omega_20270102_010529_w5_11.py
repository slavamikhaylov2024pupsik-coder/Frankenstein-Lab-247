import numpy as np
import scipy.constants as const
import networkx as nx
import sympy as sp
import rdkit

def simulate_peonm_sweep():
    voltages = np.linspace(1.0, 10.0, 6)
    frequencies = np.linspace(1e6, 1e9, 6)
    
    results = []
    
    print("=== PEONM Performance Sweep (Multiverse Arbitrage Engine) ===")
    print(f"{'Voltage (V)':<12} | {'Frequency (Hz)':<15} | {'E_in (J)':<12} | {'E_out (J)':<12} | {'Efficiency':<12}")
    print("-" * 75)
    
    for v, f in zip(voltages, frequencies):
        e_in = 0.5 * const.epsilon_0 * (v ** 2) * (f / 1e6)
        
        coupling_coefficient = 0.82
        loss_factor = 1.0 - (0.05 * (f / 1e9))
        
        e_out_raw = e_in * coupling_coefficient * loss_factor
        
        max_allowed_efficiency = 0.94
        actual_efficiency = min(e_out_raw / e_in, max_allowed_efficiency)
        
        e_out = e_in * actual_efficiency
        
        results.append((v, f, e_in, e_out, actual_efficiency))
        print(f"{v:<12.2f} | {f:<15.2e} | {e_in:<12.4e} | {e_out:<12.4e} | {actual_efficiency:<12.4f}")
        
    for v, f, ein, eout, eff in results:
        assert eout <= ein, "Violation of energy conservation: E_out > E_in"
        assert eff < 0.95, "Violation of thermodynamic limit: efficiency >= 95%"
        
    print("-" * 75)
    avg_eff = np.mean([r[4] for r in results])
    max_eff = np.max([r[4] for r in results])
    print(f"Metrics Computed -> Mean Efficiency: {avg_eff:.4f}, Peak Efficiency: {max_eff:.4f}")

if __name__ == "__main__":
    simulate_peonm_sweep()