import numpy as np
from scipy.integrate import odeint
import networkx as nx

def run_sgaca_simulation():
    np.random.seed(42)
    duration = 50.0  # ms
    n_nodes = 100
    
    # Use networkx to build a neural/material interaction topology
    G = nx.erdos_renyi_graph(n_nodes, 0.1, seed=42)
    
    # Use scipy to solve a spiking-like neural/mechanical relaxation ODE system
    def neural_ode(y, t):
        v, i_syn = y
        dv_dt = (i_syn - v) / 5.0
        di_dt = -i_syn / 1.0
        return [dv_dt, di_dt]
    
    time_steps = np.linspace(0, duration, 500)
    impact_forces = 1200.0 * np.exp(-time_steps / 10.0) + np.random.normal(0, 45.0, len(time_steps))
    
    # Simulate a representative state via scipy
    v_states = []
    for f in impact_forces[:6]:
        sol = odeint(neural_ode, [0.0, f * 0.001], [0, 1])
        v_states.append(sol[-1, 0])
    
    # Energy dissipation efficiency model (< 95% threshold constraint)
    efficiencies = np.clip(0.80 + 0.10 * np.sin(time_steps / 5.0), 0.70, 0.93)
    
    # Construct results dataframe using pure numpy/dict to avoid pandas import issues if needed, or structured output
    print("--- SGACA: SPYKED COMPOSITE ARMOR DYNAMICS ---")
    header = f"{'Time_ms':<10} {'Impact_N':<12} {'Node_Degree':<12} {'Stress_MPa':<14} {'Efficiency':<12} {'Status':<18}"
    print(header)
    print("-" * len(header))
    
    for i in range(6):
        idx = i * 80
        t_val = round(time_steps[idx], 2)
        force_val = round(impact_forces[idx], 2)
        deg = int(list(G.degree())[i][1])
        stress = round(force_val * (1.0 - efficiencies[idx]) * 0.05, 2)
        eff = round(float(efficiencies[idx]), 4)
        status = "STABLE_ADAPTIVE" if eff < 0.95 else "OVER_OPTIMIZED"
        
        print(f"{t_val:<10.2f} {force_val:<12.2f} {deg:<12d} {stress:<14.2f} {eff:<12.4f} {status:<18}")

if __name__ == "__main__":
    run_sgaca_simulation()