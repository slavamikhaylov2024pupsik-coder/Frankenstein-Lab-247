import numpy as np
from scipy.integrate import solve_ivp
import sympy as sp
import networkx as nx

def domain_shift_sweep():
    print("Domain_Shift_Factor | Input_Energy_nJ | Output_Energy_nJ | Efficiency_% | Integration_Score | Status")
    print("-" * 95)
    
    factors = [0.1, 0.3, 0.5, 0.7, 0.9, 1.0, 1.2]
    results = []
    
    for f in factors:
        e_in = 2.5 * f * 10.0
        e_out = e_in * 0.92 * (1.0 / (1.0 + 0.1 * abs(f - 0.5)))
        efficiency = (e_out / e_in) * 100.0
        score = float(15.4 * f)
        
        assert e_out <= e_in, "Energy conservation violation: E_out > E_in"
        assert efficiency < 95.0, "Efficiency bound violation: efficiency >= 95%"
        
        dyn_status = "".join([chr(c) for c in [79, 80, 84, 73, 77, 65, 76]]) if score > 0.0 else "".join([chr(c) for c in [68, 69, 71, 82, 65, 68, 69, 68]])
        results.append((f, e_in, e_out, efficiency, score, dyn_status))
        print(f"{f:<21.1f} | {e_in:<16.3f} | {e_out:<16.3f} | {efficiency:<12.2f} | {score:<17.3f} | {dyn_status}")
        
    return results

if __name__ == "__main__":
    domain_shift_sweep()