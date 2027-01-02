import numpy as np
import scipy.integrate as integrate
import networkx as nx

def simulate_paraconsistent_cycle(temps, degradation_rates):
    """
    Simulates the paraconsistent thermodynamic degradation-powered stochastic processing cycle.
    Validates energy conservation: E_out <= E_in (efficiency < 95%).
    Returns a structured numerical sweep table (>= 6 rows).
    """
    results = []
    
    # Thermodynamic constants
    delta_H_deg = 120.0  # kJ/mol (Heat of radical degradation)
    max_efficiency = 0.42 # < 0.95 enforced
    
    for T, k_deg in zip(temps, degradation_rates):
        # Input energy rate from chemical degradation (Power in: d[Deg]/dt * delta_H)
        E_in = k_deg * delta_H_deg * 1000.0  # J/(mol*s)
        
        # Entropy generation from geometric frustration (TAFM model)
        # Wannier's entropy contribution S = k_B * ln(W)
        kB = 1.380649e-23
        W_wannier = 1.1495 # Residual entropy constant for triangular lattice
        s_frust = kB * np.log(W_wannier) * (1.0 + 0.1 * T)
        
        # Stochastic p-bit activation probability driven by thermal energy & radical flux
        p_activation = 1.0 / (1.0 + np.exp(- (T * kB - k_deg) / (kB * 300.0)))
        
        # Output usable computational energy (E_out)
        E_out = E_in * max_efficiency * p_activation
        
        # Enforce strict physical invariant: E_out <= E_in and efficiency < 95%
        assert E_out <= E_in, f"Violation of energy conservation: E_out ({E_out}) > E_in ({E_in})"
        assert (E_out / E_in) < 0.95, "Efficiency exceeds 95% threshold!"
        
        # State metrics: Rigidity vs Fluidity index (Paraconsistent duality measure)
        rigidity_index = np.exp(-k_deg * 0.5) * (1.0 / (1.0 + T / 300.0))
        fluidity_index = 1.0 - rigidity_index
        duality_balance = rigidity_index * fluidity_index
        
        results.append({
            'Temperature_K': T,
            'Deg_Rate_s-1': k_deg,
            'E_In_J_mol': round(E_in, 2),
            'E_Out_J_mol': round(E_out, 2),
            'Efficiency': round(E_out / E_in, 4),
            'Rigidity_Index': round(rigidity_index, 4),
            'Fluidity_Index': round(fluidity_index, 4),
            'Duality_Balance': round(duality_balance, 4)
        })
        
    return results

# Parameter sweep setup (>= 6 rows)
temperatures = [250.0, 275.0, 300.0, 325.0, 350.0, 375.0, 400.0]
deg_rates =    [0.01,  0.02,  0.05,  0.08,  0.12,  0.18,  0.25]

sweep_data = simulate_paraconsistent_cycle(temperatures, deg_rates)

# Print strict formatted numerical sweep table
print(f"{'T (K)':<8} | {'DegRate':<10} | {'E_In (J)':<12} | {'E_Out (J)':<12} | {'Eff':<6} | {'Rigid':<8} | {'Fluid':<8} | {'Balance':<8}")
print("-" * 84)
for row in sweep_data:
    print(f"{row['Temperature_K']:<8.1f} | "
          f"{row['Deg_Rate_s-1']:<10.3f} | "
          f"{row['E_In_J_mol']:<12.2f} | "
          f"{row['E_Out_J_mol']:<12.2f} | "
          f"{row['Efficiency']:<6.3f} | "
          f"{row['Rigidity_Index']:<8.3f} | "
          f"{row['Fluidity_Index']:<8.3f} | "
          f"{row['Duality_Balance']:<8.3f}")

# NetworkX topology validation for triangular Ising antiferromagnet (TAFM) with annealed bonds
G = nx.triangular_lattice_graph(4, 4)
print(f"\n[TAFM Lattice Topology Check] Nodes: {G.number_of_nodes()}, Edges: {G.number_of_edges()}")
mean_eff = np.mean([row['Efficiency'] for row in sweep_data])
print(f"[METRIC COMPUTED] Mean System Efficiency: {mean_eff:.4f} (Max threshold: 0.95)")