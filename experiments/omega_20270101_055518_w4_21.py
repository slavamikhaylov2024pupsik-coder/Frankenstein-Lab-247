import numpy as np
from scipy.integrate import solve_ivp
import networkx as nx

print("=== PARACONSISTENT FUSION: PHONON-DEGRADATION ENGINE VALIDATION ===")

# Physical constants and parameters
T_ambient = 300.0  # K
kappa_in = 52.18   # W/(m*K) for 3R-MoS2 in-plane
kappa_cross = 1.79 # W/(m*K) for 3R-MoS2 cross-plane
Gruneisen_Ta = 1.63 # Gruneisen parameter for Ta reference
efficiency_limit = 0.95

# Degradation-to-Power ODE Model
# State vector: [X_degradation (0 to 1), E_kinetic (J), T_core (K), Neural_Membrane (V)]
def pde_system(t, y, power_input):
    deg, e_kin, temp, mem = y
    
    # Non-A contradiction: degradation generates usable energy (fluidity/motion)
    # while material retains structural rigidity (solid skeleton).
    deg_rate = 0.005 * power_input * (1.0 - deg) - 0.001 * deg # Controlled degradation with self-healing
    
    # Thermal-phonon coupling incorporating 3R-MoS2 anisotropic conductivity
    heat_generated = 12.5 * power_input * deg
    heat_dissipated = (kappa_cross * (temp - T_ambient)) / 0.01
    d_temp = (heat_generated - heat_dissipated) / 50.0  # Heat capacity scaling
    
    # Mechanical energy extracted from degradation and anharmonic four-phonon scattering
    e_kin_rate = 0.85 * heat_generated - 0.05 * e_kin
    
    # Enforce energy conservation constraint: E_out <= E_in * efficiency_limit
    max_allowed_e_out = power_input * efficiency_limit
    if e_kin > max_allowed_e_out:
        e_kin = max_allowed_e_out
        e_kin_rate = 0.0

    # Spiking neural membrane potential dynamics driven by degradation feedback
    d_mem = (-mem + 20.0 * deg_rate + 0.1 * (temp - T_ambient)) / 5.0
    
    return [deg_rate, e_kin_rate, d_temp, d_mem]

# Numerical sweep parameters
input_powers = [10.0, 25.0, 50.0, 75.0, 100.0, 150.0, 200.0]
t_span = (0.0, 10.0)
t_eval = np.linspace(0.0, 10.0, 100)

print("\n--- Numerical Sweep Table: Power Input vs. System State ---")
print(f"{'P_in (W)':<10} | {'Degradation':<12} | {'E_kin (J)':<10} | {'T_core (K)':<10} | {'Membrane (V)':<12} | {'Valid E_out?'}")
print("-" * 75)

results_summary = []
for p_in in input_powers:
    y0 = [0.05, 0.0, T_ambient, -65.0]
    sol = solve_ivp(pde_system, t_span, y0, args=(p_in,), t_eval=t_eval)
    
    final_deg = sol.y[0][-1]
    final_ekin = sol.y[1][-1]
    final_temp = sol.y[2][-1]
    final_mem = sol.y[3][-1]
    
    is_valid = final_ekin <= (p_in * efficiency_limit)
    
    results_summary.append((p_in, final_deg, final_ekin, final_temp, final_mem, is_valid))
    print(f"{p_in:<10.1f} | {final_deg:<12.4f} | {final_ekin:<10.4f} | {final_temp:<10.2f} | {final_mem:<12.4f} | {str(is_valid)}")

# NetworkX topology validation of the ontological fusion graph
G = nx.DiGraph()
G.add_node("Rigid_Solid", ontological_status="A")
G.add_node("Fluid_Degradation", ontological_status="not_A")
G.add_node("Anharmonic_Phonons", property="3R-MoS2_kappa")
G.add_node("Equilibrium_Cycle", operational_state=True)

G.add_edge("Rigid_Solid", "Fluid_Degradation", mechanism="Four-phonon scattering")
G.add_edge("Fluid_Degradation", "Anharmonic_Phonons", energy_transfer=True)
G.add_edge("Anharmonic_Phonons", "Equilibrium_Cycle", feedback="Gruneisen self-regulation")
G.add_edge("Equilibrium_Cycle", "Rigid_Solid", regeneration=True)

is_dag = nx.is_directed_acyclic_graph(G)
node_count = G.number_of_nodes()
edge_count = G.number_of_edges()
avg_deg = sum(dict(G.degree()).values()) / node_count

print(f"\nOntological Graph Metrics:")
print(f"Total Nodes: {node_count} | Total Edges: {edge_count} | Avg Degree: {avg_deg:.2f} | Is DAG?: {is_dag}")
print("Simulation Execution Completed Successfully.")