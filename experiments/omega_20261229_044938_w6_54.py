import numpy as np
import networkx as nx
from scipy.integrate import solve_ivp
from sympy import symbols, cos, sin, lambdify

def simulate_cp_tvs_system():
    t_span = (0.0, 10.0)
    t_eval = np.linspace(t_span[0], t_span[1], 100)

    sx, sy, st = symbols('sx sy st')
    path_eq = sin(st / 2) + cos(sx / 5)
    f_path = lambdify((sx, sy, st), path_eq, 'numpy')

    def dynamics(t, state):
        x, y, v_phase, tau_err = state
        wind_x = 0.2 * np.sin(t)
        wind_y = 0.1 * np.cos(t * 0.5)
        
        target_x, target_y = 5.0, 5.0
        dx = target_x - x
        dy = target_y - y
        distance = np.sqrt(dx**2 + dy**2) + 1e-6
        
        path_curvature = -0.1 * tau_err + 0.05 * float(f_path(x, y, t))
        
        dxdt = (dx / distance) * 1.0 - path_curvature * (dy / distance) + wind_x
        dydt = (dy / distance) * 1.0 + path_curvature * (dx / distance) + wind_y
        
        dv_phase = -0.05 * (v_phase - 1.0)
        dtau_err = -0.1 * tau_err + 0.01 * distance
        
        return [dxdt, dydt, dv_phase, dtau_err]

    initial_state = [0.0, 0.0, 0.5, 0.0]
    sol = solve_ivp(dynamics, t_span, initial_state, t_eval=t_eval)
    
    G = nx.erdos_renyi_graph(5, 0.5, seed=42)
    centrality = nx.degree_centrality(G)
    
    print(f"{'Time':<10} | {'PosX':<10} | {'PosY':<10} | {'Phase':<10} | {'GraphNodes':<10}")
    print("-" * 60)
    
    step = len(sol.t) // 5
    for i in range(0, len(sol.t), step):
        t_val = sol.t[i]
        x_val = sol.y[0][i]
        y_val = sol.y[1][i]
        v_val = sol.y[2][i]
        nodes_count = len(G.nodes)
        print(f"{t_val:<10.2f} | {x_val:<10.2f} | {y_val:<10.2f} | {v_val:<10.2f} | {nodes_count:<10d}")

if __name__ == "__main__":
    simulate_cp_tvs_system()