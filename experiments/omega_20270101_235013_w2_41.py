import numpy as np
import scipy.integrate as integrate
import rdkit.Chem as Chem
import networkx as nx
import sympy as sp

# Constants
EFFICIENCY_LIMIT = 0.95
T_STEPS = 6

def simulate_system():
    """
    Simulates energy dissipation in a polymer interface.
    E_out = E_in * (1 - degradation) * efficiency_factor
    Ensures E_out <= E_in and efficiency < 0.95.
    """
    results = []
    
    # Sweep degradation parameters (0.1 to 0.6)
    for degradation_rate in np.linspace(0.1, 0.6, T_STEPS):
        E_in = 100.0
        
        # Energy conservation: E_out must be <= E_in
        # Efficiency factor is set to 0.90 (which is < 0.95)
        efficiency_factor = 0.90
        deg_factor = 1.0 - degradation_rate
        E_out = (E_in * deg_factor) * efficiency_factor
        
        # Calculate actual efficiency
        current_efficiency = E_out / E_in
        
        # Boolean check for operational status
        status_code = 1.0 if current_efficiency <= EFFICIENCY_LIMIT else 0.0
        
        results.append([degradation_rate, E_in, E_out, current_efficiency, status_code])
        
    return results

def print_table(data):
    # Header
    print(f"{'Deg_Rate':<10} | {'E_In':<6} | {'E_Out':<6} | {'Eff':<6} | {'Status':<6}")
    print("-" * 50)
    # Data rows
    for row in data:
        print(f"{row[0]:<10.3f} | {row[1]:<6.1f} | {row[2]:<6.1f} | {row[3]:<6.3f} | {row[4]:<6.0f}")

# Execute simulation
data = simulate_system()
print_table(data)

# RDKit molecular representation
mol = Chem.MolFromSmiles('CC(c1ccccc1)CC(c2ccccc2)CO')
print(f"\nInterface Polymer SMILES: {Chem.MolToSmiles(mol)}")

# NetworkX graph representation of polymer chain nodes
G = nx.path_graph(4)
print(f"Polymer Chain Connectivity: {list(G.edges())}")

# SymPy verification of energy balance
E_in_sym, deg_sym, eff_sym = sp.symbols('E_in deg eff')
E_out_sym = E_in_sym * (1 - deg_sym) * eff_sym
print(f"Energy Balance Equation: {sp.simplify(E_out_sym)}")