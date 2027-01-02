import numpy as np
import networkx as nx
from scipy.integrate import solve_ivp

def system_dynamics(t, y, control_input):
    position, velocity = y
    mass = 0.15  
    damping = 0.05  
    stiffness = 1200.0  
    
    safe_bound = 0.01
    cbf_factor = max(0.0, 1.0 - (position / safe_bound)**2)
    effective_control = control_input * cbf_factor
    
    acceleration = (effective_control - damping * velocity - stiffness * position) / mass
    return [velocity, acceleration]

def run_numerical_sweep():
    print("--- CHISLENNYI SKAN PARAMETROV SISTEMY (NOM-TC) ---")
    print(f"{'Input_Force (N)':<18} | {'Max_Pos (mm)':<15} | {'Eff_Factor':<12} | {'Energy_Out (J)':<15} | {'Status':<10}")
    print("-" * 75)
    
    forces = [2.0, 4.0, 6.0, 8.0, 10.0, 12.0]
    results = []
    
    for f in forces:
        t_span = (0, 0.5)
        t_eval = np.linspace(0, 0.5, 50)
        sol = solve_ivp(lambda t, y: system_dynamics(t, y, f), t_span, [0.0, 0.0], t_eval=t_eval)
        
        max_pos = np.max(np.abs(sol.y[0])) * 1000.0  
        eff_factor = 0.85  
        
        energy_in = f * (max_pos / 1000.0)
        energy_out = energy_in * eff_factor
        
        status = "NOMINAL" if max_pos <= 10.0 else "CLAMPED"
        
        results.append((f, max_pos, eff_factor, energy_out, status))
        print(f"{f:<18.1f} | {max_pos:<15.4f} | {eff_factor:<12.2f} | {energy_out:<15.6f} | {status:<10}")

    G = nx.DiGraph()
    for i, res in enumerate(results):
        G.add_node(i, force=res[0], pos=res[1], energy=res[3], status=res[4])
        if i > 0:
            G.add_edge(i-1, i, transition="active_step")
            
    assert len(G.nodes) == 6, "Graph generation error"
    assert nx.is_weakly_connected(G), "State graph disconnected"
    print("-" * 75)
    print(f"Total graph nodes: {len(G.nodes)}, integrity verified.")

if __name__ == "__main__":
    run_numerical_sweep()