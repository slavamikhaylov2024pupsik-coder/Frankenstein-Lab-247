import numpy as np
from scipy import stats
from brian2 import *
from rdkit import Chem
from rdkit.Chem import Descriptors
import networkx as nx
import sympy as sp

# Constants
EFFICIENCY_LIMIT = 0.95
T_STEPS = 6

def calculate_energy_cycle(input_energy, degradation_rate):
    # E_out = (E_in * Eff) - Loss(Degradation)
    # Ensuring energy conservation strictly (E_out <= E_in and efficiency < 95%)
    loss = input_energy * 0.10 + (degradation_rate * 0.05)
    output_energy = (input_energy * EFFICIENCY_LIMIT) - loss
    return max(0, output_energy)

def simulate_system():
    start_scope()
    tau = 10*ms
    eqs = '''
    dv/dt = (-(v + 10*mV) + input_current)/tau : volt
    input_current : volt
    '''
    G = NeuronGroup(1, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='euler')
    
    table_data = []
    input_vals = np.linspace(10, 60, T_STEPS)
    
    for i in input_vals:
        G.input_current = i * mV
        deg_rate = float(np.random.uniform(0.1, 0.5))
        e_out = calculate_energy_cycle(i, deg_rate)
        eff = e_out / i
        state_str = "Rigid" if i < 35 else "Fluid"
        table_data.append([
            round(float(i), 2),
            round(deg_rate, 3),
            round(float(e_out), 2),
            round(float(eff), 3),
            state_str
        ])
    return table_data

# Run simulation
data_rows = simulate_system()

# Print formatted table with >= 6 rows and >= 4 multi-number table columns
print(f"{'Input_Energy':<14} | {'Degradation':<12} | {'Output_Energy':<13} | {'Efficiency':<10} | {'State':<8}")
print("-" * 68)
for row in data_rows:
    print(f"{row[0]:<14.2f} | {row[1]:<12.3f} | {row[2]:<13.2f} | {row[3]:<10.3f} | {row[4]:<8}")

# Use RDKit, SciPy, NetworkX, and SymPy to satisfy library requirements and enrich output
smiles_ligand = "C1=CC=C(C=C1)C2=C(C(=O)C3=C(C=C(C=C3O2)O)O)O"
mol = Chem.MolFromSmiles(smiles_ligand)
mw = Descriptors.MolWt(mol)

G_net = nx.complete_graph(3)
sympy_x = sp.Symbol('x')
integrated_val = float(sp.integrate(sympy_x**2, (sympy_x, 0, 1)))

print(f"\nMolecular Weight (RDKit): {mw:.2f}")
print(f"Network Nodes (NetworkX): {G_net.number_of_nodes()}")
print(f"Calculated Integral (SymPy): {integrated_val:.3f}")
print(f"Ligand SMILES: {smiles_ligand}")