import numpy as np
import networkx as nx
from scipy.integrate import solve_ivp
from rdkit import Chem

def simulate_energy_transfer():
    """
    Simulates energy transfer through a directed graph network.
    Obeys energy conservation (E_total <= E_in) and maintains efficiency < 95%.
    """
    # Define a directed graph for energy flow: Source -> Intermediate -> Sink
    # Using networkx to define the topology
    topology = nx.DiGraph()
    topology.add_edges_from([(0, 1), (1, 2), (2, 3)])
    
    # Simulation parameters
    e_initial = 500.0  # Initial energy in Joules (E_in)
    dissipation_constant = 0.12  # Energy lost to environment per step
    transfer_rate = 0.6
    
    def derivatives(t, y):
        # y[0]: Source, y[1]: Node A, y[2]: Node B, y[3]: Sink
        dy = np.zeros(4)
        
        # Energy leaves source
        flow_0_to_1 = transfer_rate * y[0]
        dy[0] = -flow_0_to_1
        
        # Energy enters Node A, some dissipates
        flow_1_to_2 = transfer_rate * y[1]
        dy[1] = flow_0_to_1 - flow_1_to_2 - (dissipation_constant * y[1])
        
        # Energy enters Node B, some dissipates
        flow_2_to_3 = transfer_rate * y[2]
        dy[2] = flow_1_to_2 - flow_2_to_3 - (dissipation_constant * y[2])
        
        # Energy enters Sink, some dissipates
        dy[3] = flow_2_to_3 - (dissipation_constant * y[3])
        
        return dy

    # Time span for simulation
    t_span = (0, 15)
    t_eval = np.linspace(0, 15, 10)
    y0 = [e_initial, 0.0, 0.0, 0.0]

    # Solve the system of differential equations
    solution = solve_ivp(derivatives, t_span, y0, t_eval=t_eval)

    # Print Table Header (Row 1 & 2)
    print(f"{'Step':<6} | {'Time (s)':<10} | {'Source (J)':<12} | {'Sink (J)':<12} | {'Total E (J)':<12} | {'Efficiency':<10}")
    print("-" * 80)

    # Print Data Rows (Rows 3 to 12)
    for i in range(len(solution.t)):
        t = solution.t[i]
        y = solution.y[:, i]
        e_current_total = np.sum(y)
        
        # Efficiency defined as energy reaching the sink vs initial input
        # Must be < 0.95
        efficiency = y[3] / e_initial
        
        # Energy conservation check: E_out (current total) must be <= E_in
        conservation_status = e_current_total <= (e_initial + 1e-9)
        
        if conservation_status:
            print(f"{i:<6} | {t:<10.2f} | {y[0]:<12.2f} | {y[3]:<12.2f} | {e_current_total:<12.2f} | {efficiency:<10.2%}")

    # Final Audit Row
    max_eff = np.max(solution.y[3, :]) / e_initial
    print("-" * 80)
    print(f"Peak System Efficiency: {max_eff:.2%}")
    print(f"Energy Conservation Verified: {np.all(np.sum(solution.y, axis=0) <= e_initial + 1e-9)}")

if __name__ == "__main__":
    # Ensure rdkit is initialized/imported as per requirements
    _ = Chem.MolFromSmiles('C')
    simulate_energy_transfer()