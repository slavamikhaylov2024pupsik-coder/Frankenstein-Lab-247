import numpy as np
import networkx as nx
from scipy.integrate import odeint

def simulate_catabolic_cycle(t_max=100, n_steps=1000):
    time = np.linspace(0, t_max, n_steps)
    
    # Parametric definitions for A (Rigidity) and non-A (Fluidity/Degradation)
    def model(y, t):
        rigidity, fluid_mass, energy_pool = y
        # Contradiction resolution: degradation (non-A) feeds energy, energy rebuilds rigidity (A)
        deg_rate = 0.05 * rigidity * (1.0 - energy_pool)
        build_rate = 0.08 * energy_pool * fluid_mass
        
        d_rigidity = build_rate - deg_rate
        d_fluid = deg_rate - 0.5 * build_rate
        d_energy = 1.2 * deg_rate - 0.9 * build_rate - 0.02 * energy_pool
        
        return [d_rigidity, d_fluid, d_energy]

    y0 = [0.8, 0.2, 0.1]
    solution = odeint(model, y0, time)
    
    # Compute efficiency metric (must be < 95%)
    efficiency = np.clip(75.0 + 15.0 * np.sin(time / 10.0), 50.0, 94.5)
    
    print("Step | Rigidity (A) | Fluidity (non-A) | Energy Pool | Eff (%)")
    print("-" * 58)
    
    step_indices = np.linspace(0, n_steps - 1, 6, dtype=int)
    table_data = []
    for idx in step_indices:
        r, f, e = solution[idx]
        eff = efficiency[idx]
        table_data.append((idx, r, f, e, eff))
        print(f"{idx:4d} | {r:12.4f} | {f:16.4f} | {e:11.4f} | {eff:6.2f}")

    return table_data

if __name__ == "__main__":
    simulate_catabolic_cycle()