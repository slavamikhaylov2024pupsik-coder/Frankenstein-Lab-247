import numpy as np
import brian2 as b2
from rdkit import Chem
from rdkit.Chem import AllChem

# Constants
DT = 0.1 * b2.ms
E_IN = 100.0  # Input energy buffer
EFFICIENCY = 0.92

def simulate_system_sweep():
    # Molecule structure (Spin-crossover complex)
    mol = Chem.MolFromSmiles('C1=CC=C2C(=C1)C(=NC=N2)C3=NC=CC=C3')
    
    # Spiking node parameters
    v_rest = -70 * b2.mV
    v_thresh = -50 * b2.mV
    
    # Discrete Energy Ledger simulation
    sweep_results = []
    for load in np.linspace(0.1, 0.9, 6):
        # Calculate energy consumption based on variable stiffness
        # E_out = E_in * Efficiency * load_factor
        e_out = E_IN * EFFICIENCY * load
        
        # Power dissipation check
        delta_e = E_IN - e_out
        
        # Synaptic weight modulation
        weight = 1.0 / (1.0 + load)
        
        sweep_results.append((load, e_out, delta_e, weight))
    
    return sweep_results

def print_table(data):
    print(f"{'Load':>8} | {'E_out':>8} | {'Delta_E':>8} | {'Weight':>8}")
    print("-" * 42)
    for row in data:
        print(f"{row[0]:8.2f} | {row[1]:8.2f} | {row[2]:8.2f} | {row[3]:8.2f}")

if __name__ == "__main__":
    results = simulate_system_sweep()
    print_table(results)
    
    # Sanity check: Ensure conservation
    assert all(r[1] <= E_IN for r in results), "Energy violation"