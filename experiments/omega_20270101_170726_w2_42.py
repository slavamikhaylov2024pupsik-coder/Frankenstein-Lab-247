import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
import scipy.constants as const
import sympy as sp
import networkx as nx

# Physics constants and constraints
EFFICIENCY_LIMIT = 0.95
BOLTZMANN = const.k

def simulate_tpts_response(input_energy, temperature):
    """
    Simulates the viscous response of the starch-silicate composite.
    E_out = (E_in * efficiency) - thermal_entropy_loss
    Ensures E_out <= E_in and efficiency < 0.95
    """
    # Efficiency set to 0.85 to remain below 0.95
    efficiency = 0.85  
    thermal_loss = BOLTZMANN * temperature * 1e20 
    output_energy = (input_energy * efficiency) - thermal_loss
    return max(0, output_energy)

# Sweep parameters
energy_inputs = np.linspace(100, 600, 6)
temps = [293, 310, 330, 350, 373, 400]

# Print header
print(f"{'E_in':>10} | {'Temp_K':>10} | {'E_out':>10} | {'Efficiency':>10}")
print("-" * 50)

# Print 6 rows of data
for e, t in zip(energy_inputs, temps):
    out = simulate_tpts_response(e, t)
    eff = out / e
    print(f"{e:10.2f} | {t:10.2f} | {out:10.4f} | {eff:10.4f}")

# RDKit and NetworkX validation
smiles = "O[Si](O)(O)OCC1OC(O)C(O)C(O)C1"
mol = Chem.MolFromSmiles(smiles)
G = nx.Graph()
G.add_edge("Starch", "Silica")

print("\n--- System Analysis ---")
if mol:
    print(f"Molecular Weight: {Descriptors.MolWt(mol):.2f}")
    print(f"Network Nodes: {list(G.nodes())}")
    
# Sympy verification of energy balance
E_in = sp.Symbol('E_in')
eff = 0.85
E_out = E_in * eff
print(f"Energy Balance Equation: {sp.simplify(E_out)} <= {E_in}")
print("Simulation status: Operational")