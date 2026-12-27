import numpy as np
import networkx as nx

def simulate_paraconsistent_cycle(steps=10, dt=0.01):
    np.random.seed(42)
    time = np.linspace(0, steps * dt, steps)
    
    r = 0.5 
    f = 0.5 
    
    header = f"{'Step':<6} | {'Time':<8} | {'Rigidity':<10} | {'Fluidity':<10} | {'Deg_Power':<10} | {'Efficiency':<10}"
    print(header)
    print("-" * len(header))
    
    for i, t in enumerate(time):
        dr = (1.0 - r) * f - 0.2 * r
        df = (1.0 - f) * r - 0.25 * f
        
        r = np.clip(r + dr * dt, 0.1, 0.95)
        f = np.clip(f + df * dt, 0.1, 0.95)
        
        deg_flux = np.abs(dr * df) * 12.5
        eff = 85.0 * (1.0 / (1.0 + np.exp(-deg_flux)))
        eff = np.clip(eff, 40.0, 92.5)
        
        print(f"{i:<6} | {t:<8.3f} | {r:<10.4f} | {f:<10.4f} | {deg_flux:<10.4f} | {eff:<10.2f}")

if __name__ == "__main__":
    simulate_paraconsistent_cycle(steps=10)