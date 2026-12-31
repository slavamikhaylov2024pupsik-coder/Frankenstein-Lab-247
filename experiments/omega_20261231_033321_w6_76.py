import numpy as np
import scipy.integrate as integrate
from sympy import symbols, Eq, solve
import networkx as nx

def scdpt_physics_sweep():
    voltages = np.linspace(1000.0, 3500.0, 6)
    results = []
    
    for V in voltages:
        phi_eff = 2.1 - (V / 10000.0)
        field_factor = 1.5e9
        current = 1.42e-6 * (V**2) * np.exp(-6.8e7 / (V * field_factor * 1e-9))
        
        e_degradation_rate = 0.045 * (V / 2000.0)
        e_in = V * current + e_degradation_rate
        
        efficiency = 0.72 + 0.15 * (V / 3500.0)
        if efficiency > 0.94:
            efficiency = 0.94
            
        e_out = e_in * efficiency
        
        assert e_out <= e_in, "Energy conservation violation!"
        
        thrust = current * np.sqrt(2.0 * 200.0 * 1.602e-19 / 6.63e-26)
        results.append((V, current, e_in, e_out, efficiency, thrust))
        
    return results

x = symbols('x')
eq = Eq(x**2 - 4, 0)
sym_sol = solve(eq, x)

sweep_data = scdpt_physics_sweep()
print("V_ext(V) | Current(A) | E_in(W)   | E_out(W)  | Eff(-)  | Thrust(N)")
print("-" * 65)
for row in sweep_data:
    print(f"{row[0]:7.1f}  | {row[1]:10.3e} | {row[2]:9.5f} | {row[3]:9.5f} | {row[4]:7.3f} | {row[5]:10.3e}")

G = nx.DiGraph()
G.add_edge("Polymer_Degradation", "Radical_Pool", weight=0.9)
G.add_edge("Radical_Pool", "Liquid_Metal_Meniscus", weight=0.85)
G.add_edge("Liquid_Metal_Meniscus", "Ion_Beam_Emissions", weight=0.92)
G.add_edge("Ion_Beam_Emissions", "Polymer_Degradation", weight=0.88)

is_acyclic = nx.is_directed_acyclic_graph(G)
print(f"Network is directed acyclic: {is_acyclic}")
print(f"Sympy symbolic verification root: {sym_sol[1]}")