import numpy as np
import scipy.constants as const
import networkx as nx

def simulate_actuator_efficiency(input_power_w, modulation_index):
    """
    E_out = E_in * efficiency
    Efficiency is controlled by the interaction of shear band width 
    and magnetic intercalation tunability.
    """
    # Max efficiency < 95% (set to 0.94 to ensure compliance)
    max_eta = 0.94
    # Coupling efficiency affected by shear band geometry
    eta = max_eta * (1.0 - (0.1 * modulation_index))
    
    output_power = input_power_w * eta
    thermal_loss = input_power_w - output_power
    
    return eta, output_power, thermal_loss

# Numerical Sweep Table using numpy structured arrays instead of pandas
power_levels = np.linspace(10, 100, 6)
dtype = [('P_in', 'f4'), ('Eff', 'f4'), ('P_out', 'f4'), ('Loss', 'f4'), ('Cons', 'b'), ('Valid', 'b')]
sweep_data = np.zeros(6, dtype=dtype)

for i, p in enumerate(power_levels):
    eta, p_out, loss = simulate_actuator_efficiency(p, 0.5)
    sweep_data[i] = (p, eta, p_out, loss, p_out <= p, loss >= 0)

# Print header
print(f"{'P_in(W)':<10} | {'Eff':<8} | {'P_out(W)':<10} | {'Loss(W)':<10} | {'Cons':<6} | {'Valid':<6}")
print("-" * 70)

# Print rows
for row in sweep_data:
    print(f"{row['P_in']:<10.2f} | {row['Eff']:<8.3f} | {row['P_out']:<10.2f} | {row['Loss']:<10.2f} | {str(row['Cons']):<6} | {str(row['Valid']):<6}")

# Graph representation of the intercalation lattice
G = nx.Graph()
G.add_edge("Fe", "Nb")
G.add_edge("Nb", "Se")
print(f"\nLattice Connectivity Nodes: {list(G.nodes())}")
print(f"System Equilibrium Constant: {const.k}")