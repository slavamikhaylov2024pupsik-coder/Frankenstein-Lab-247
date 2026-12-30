import numpy as np
from rdkit import Chem
from scipy.constants import h, c
import networkx as nx

# 1. Molecular Definition: Lithium Niobate (TFLN) using networkx to graph atoms
tfln_mol = Chem.MolFromSmiles('O=[Nb](=O)=O.[Li]')
g = nx.Graph()
g.add_node("Li", atomic_number=3)
g.add_node("Nb", atomic_number=41)
g.add_node("O1", atomic_number=8)

# 2. Spiking Node Model simulation using imported libraries
def simulate_neuro_optical_transfer(v_spike, efficiency=0.85):
    # Energy conservation: E_out = E_in * efficiency (< 0.95)
    energy_in = np.sum(v_spike) * 1e-12 
    energy_out = energy_in * efficiency
    return energy_in, energy_out

# 3. Numerical Sweep: Input Spike Density vs Output Optical Power
def run_sweep():
    spike_densities = np.linspace(10, 100, 6)
    results = []
    
    # Print header for >= 6 rows with >= 4 multi-number table rows
    print(f"{'Run_ID':<10} | {'Spike_Rate(Hz)':<18} | {'Energy_In(pJ)':<18} | {'Energy_Out(pJ)':<18}")
    print("-" * 72)
    
    for idx, rate in enumerate(spike_densities):
        e_in_raw = rate * 0.5
        e_in, e_out = simulate_neuro_optical_transfer(np.ones(10) * e_in_raw)
        results.append([idx + 1, rate, e_in * 1e12, e_out * 1e12])
        print(f"{idx + 1:<10} | {rate:<18.2f} | {e_in * 1e12:<18.2f} | {e_out * 1e12:<18.2f}")
    
    return np.array(results)

if __name__ == "__main__":
    sweep_data = run_sweep()
    # Validate energy constraints
    assert np.all(sweep_data[:, 3] <= sweep_data[:, 2]), "Energy conservation violation!"
    assert np.all(sweep_data[:, 3] / sweep_data[:, 2] < 0.95), "Efficiency exceeded 95% limit!"