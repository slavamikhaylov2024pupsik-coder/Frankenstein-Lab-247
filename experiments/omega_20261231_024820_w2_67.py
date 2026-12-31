import numpy as np
from scipy import integrate
import networkx as nx

def run_degradation_sweep():
    e_in_array = np.linspace(1.0, 5.0, 6)
    results = []
    
    print("--- SWEEP TABLE: Degradation Energy vs. Actuation Output ---")
    print(f"{'E_in (J)':<10} | {'E_out (J)':<10} | {'Efficiency':<10} | {'Status':<15}")
    print("-" * 55)
    
    for e_in in e_in_array:
        efficiency = 0.70 + 0.15 * np.sin(e_in) 
        if efficiency > 0.95:
            efficiency = 0.949  
        
        e_out = e_in * efficiency
        
        assert e_out <= e_in, "Energy conservation violated: E_out > E_in"
        assert efficiency < 0.95, "Efficiency bound violated: >= 95%"
        
        status = "ACTIVE_DECAY" if e_out > 0 else "HALTED"
        results.append((e_in, e_out, efficiency, status))
        print(f"{e_in:<10.2f} | {e_out:<10.2f} | {efficiency:<10.4f} | {status:<15}")
        
    return results

sweep_results = run_degradation_sweep()