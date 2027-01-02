import numpy as np
import scipy.constants as const
import sympy as sp
import networkx as nx

def simulate_degradation_cycle(steps=6):
    efficiency = 0.92
    results = []
    
    s = 1.0 
    v_val = -70.0
    
    header = f"{'Step':<6} | {'Substrate':<12} | {'Potential':<12} | {'E_In':<10} | {'E_Out':<10} | {'Status':<10}"
    print(header)
    print("-" * len(header))
    
    for i in range(steps):
        mass_loss = 0.15 * s
        e_in = mass_loss * 5.0 
        e_out = e_in * efficiency
        
        v_val += (e_out * 10.0) - (0.1 * (v_val - (-70.0)))
        s -= mass_loss
        
        status = "Active" if s > 0.1 else "Critical"
        
        print(f"{i+1:<6} | {round(s, 4):<12} | {round(v_val, 2):<12} | {round(e_in, 4):<10} | {round(e_out, 4):<10} | {status:<10}")
        
        results.append((i + 1, round(s, 4), round(v_val, 2), round(e_in, 4), round(e_out, 4)))
    
    return results

data = simulate_degradation_cycle(steps=6)