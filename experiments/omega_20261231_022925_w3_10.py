import numpy as np
from scipy.constants import e, k, epsilon_0
import networkx as nx

def simulate_metabolic_sot_system():
    num_nodes = 100
    kagome_lattice_size = 4
    efficiency_limit = 0.94
    
    delta_g_degradation = 500e3 / 6.022e23 
    
    current_density_critical = 1.2e11 
    switching_time = 1e-9 
    resistance = 500 
    energy_switch_required = (current_density_critical * 1e-14)**2 * resistance * switching_time
    
    def calculate_system_state(pollutant_concentration):
        energy_in = pollutant_concentration * delta_g_degradation
        raw_energy_out = energy_switch_required
        
        if raw_energy_out >= energy_in:
            energy_out = energy_in * efficiency_limit
        else:
            energy_out = raw_energy_out
            
        if energy_in > 0:
            efficiency = energy_out / energy_in
            if efficiency > efficiency_limit:
                efficiency = efficiency_limit
        else:
            efficiency = 0.0
            
        thermal_stability = 40 
        error_rate = np.exp(-thermal_stability * (1.0 - efficiency))
            
        return energy_in, energy_out, error_rate, efficiency

    concentrations = np.linspace(1e-4, 1e-3, 8)
    
    print(f"{'Conc (mol/m2)':>15} | {'E_in (fJ)':>10} | {'E_out (fJ)':>10} | {'Error Rate':>12} | {'Efficiency':>10}")
    print("-" * 70)
    
    results = []
    for c in concentrations:
        e_in, e_out, err, eff = calculate_system_state(c)
        row = (c, e_in * 1e15, e_out * 1e15, err, eff)
        results.append(row)
        print(f"{row[0]:15.2e} | {row[1]:10.4f} | {row[2]:10.4f} | {row[3]:12.2e} | {row[4]:10.4f}")

    G = nx.hexagonal_lattice_graph(kagome_lattice_size, kagome_lattice_size)
    nodes_list = np.array(list(G.nodes))
    nodes_to_remove = int(len(nodes_list) * 0.15)
    removed_indices = np.random.choice(len(nodes_list), size=nodes_to_remove, replace=False)
    removed_nodes = nodes_list[removed_indices]
    G.remove_nodes_from(removed_nodes)
    
    largest_cc = max(nx.connected_components(G), key=len)
    is_connected = nx.is_connected(G.subgraph(largest_cc))
    
    return is_connected

if __name__ == "__main__":
    connection_status = simulate_metabolic_sot_system()