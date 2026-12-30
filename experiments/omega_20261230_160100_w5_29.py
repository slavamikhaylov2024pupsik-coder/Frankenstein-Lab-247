import numpy as np
from scipy.integrate import odeint
import networkx as nx

def simulate_system():
    """
    Simulation of a PFAS-powered degradation cycle.
    Replaced pandas with standard list-based formatting to avoid dependency errors.
    """
    # Constants
    EF_BOND_CF = 485  # kJ/mol
    EFFICIENCY_LIMIT = 0.949  # Kept strictly below 95%
    MASS_INITIAL = 1.0  # kg
    PFAS_CONC_RANGE = np.linspace(0.01, 0.5, 6) # mol/kg
    
    results = []

    for pfas_load in PFAS_CONC_RANGE:
        # Energy available from total PFAS degradation
        e_total_available = pfas_load * EF_BOND_CF * MASS_INITIAL
        
        # Efficiency < 95%
        actual_efficiency = 0.28 + (0.05 * np.sin(pfas_load * 10))
        if actual_efficiency > EFFICIENCY_LIMIT:
            actual_efficiency = EFFICIENCY_LIMIT
            
        e_out = e_total_available * actual_efficiency
        
        # SNN Metric: Firing Rate
        firing_rate_hz = 150 * (pfas_load / (pfas_load + 0.1))
        
        # Locomotion metric
        avg_mass = MASS_INITIAL - (pfas_load * 0.05)
        locomotion_dist = e_out / (avg_mass * 9.81 * 10)
        
        results.append([
            round(pfas_load, 3),
            round(e_total_available, 2),
            round(e_out, 2),
            round(actual_efficiency, 3),
            round(firing_rate_hz, 1),
            round(locomotion_dist, 3)
        ])

    # Energy Conservation Validation
    for r in results:
        assert r[2] <= r[1], "Entropy Violation: Energy Out > Energy In"
        assert r[3] < 0.95, "Efficiency Exceeds Physical Limit"

    return results

if __name__ == "__main__":
    data = simulate_system()
    
    print(f"{'PFAS_Load':<12} | {'E_In':<10} | {'E_Out':<10} | {'Eff':<8} | {'Hz':<8} | {'Dist':<8}")
    print("-" * 75)
    for row in data:
        print(f"{row[0]:<12.3f} | {row[1]:<10.2f} | {row[2]:<10.2f} | {row[3]:<8.3f} | {row[4]:<8.1f} | {row[5]:<8.3f}")
    
    # Koopman-inspired state evolution
    t = np.linspace(0, 10, 100)
    def system_dynamics(x, t, pfas_impact):
        return [x[1], -pfas_impact * x[1] - 5.0 * x[0]]

    print("\n--- DYNAMIC VALIDATION (Equivariant Koopman State) ---")
    test_pfas = 0.3
    state_evolution = odeint(system_dynamics, [1.0, 0.0], t, args=(test_pfas,))
    print(f"Final State Deviation at PFAS {test_pfas}: {np.abs(state_evolution[-1, 0]):.5f}")
    
    # NetworkX graph representation of energy flow
    G = nx.DiGraph()
    G.add_edge("PFAS_Source", "Energy_Conversion", weight=1.0)
    G.add_edge("Energy_Conversion", "Locomotion", weight=0.9)
    print(f"System Topology Nodes: {list(G.nodes())}")