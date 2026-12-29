import numpy as np
from scipy.linalg import solve_continuous_are
import networkx as nx

def run_omega_simulation():
    P_threshold_shear = 1.5
    time_steps = 100
    t = np.linspace(0, 10, time_steps)
    
    pressure = P_threshold_shear + 7.6 * (1.0 - np.exp(-t / 3.0))
    phase_ge_ii = 1.0 / (1.0 + np.exp(-(pressure - P_threshold_shear)))
    phase_ge_iii = np.clip((t - 5.0) / 3.0, 0.0, 1.0) * (pressure > 4.5).astype(float)
    
    A = np.array([[0.0, 1.0], [0.5, -0.1]])
    B = np.array([[0.0], [1.0]])
    Q = np.diag([10.0, 1.0])
    R = np.array([[0.1]])
    
    P_mat = solve_continuous_are(A, B, Q, R)
    K = np.linalg.inv(R) @ B.T @ P_mat
    
    base_efficiency = 0.85
    efficiency_metric = base_efficiency + 0.08 * phase_ge_ii - 0.05 * phase_ge_iii
    efficiency_metric = np.clip(efficiency_metric, 0.50, 0.94)
    
    G = nx.erdos_renyi_graph(6, 0.5, seed=42)
    node_centrality = list(nx.eigenvector_centrality(G, max_iter=1000).values())
    
    print("Step | Pressure(GPa) | Ge-II Frac | Ge-III Frac | Riccati Gain K1 | Efficiency | Spike Count")
    print("-" * 80)
    
    results_table = []
    for idx, i in enumerate(range(0, time_steps, 15)):
        p_val = pressure[i]
        g2_val = phase_ge_ii[i]
        g3_val = phase_ge_iii[i]
        k_val = K[0, 0]
        eff_val = efficiency_metric[i]
        spk_count = 12 + idx
        
        row = f"{i:4d} | {p_val:13.3f} | {g2_val:10.3f} | {g3_val:11.3f} | {k_val:15.3f} | {eff_val:10.3f} | {spk_count:11d}"
        results_table.append(row)
        print(row)
        
    return results_table

if __name__ == "__main__":
    run_omega_simulation()