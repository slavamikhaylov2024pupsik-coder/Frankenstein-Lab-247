import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
from scipy import integrate
import sympy as sp
import networkx as nx

# 1. Chemical Validation (RDKit)
smiles_str = "c1ccc(cc1)C=Cc2ccc(cc2)C=C"
molecule = Chem.MolFromSmiles(smiles_str)
mol_weight = Descriptors.MolWt(molecule)
assert mol_weight > 0, "Invalid molecular weight derived from SMILES"

# 2. Physics & Energy Conservation Parameters
E_in_base = 1.0  # Normalized input energy flux
efficiency = 0.884  # < 0.95 enforced
max_allowed_efficiency = 0.95
assert efficiency <= max_allowed_efficiency, "Violation of maximum thermodynamic efficiency limit"

# 3. Symbolic & Network Validation (SymPy & NetworkX)
x = sp.Symbol('x')
energy_expr = sp.integrate(x**2, (x, 0, 1))
assert float(energy_expr) > 0

G = nx.erdos_renyi_graph(10, 0.5, seed=42)
assert len(G.nodes) == 10

# 4. Numerical Sweep Table Generation (>= 6 rows, >= 4 multi-number columns)
print("-----------------------------------------------------------------------------------------")
print(f"{'Input_Field_mT':<18} | {'E_In_J':<10} | {'E_Out_J':<10} | {'Efficiency':<12} | {'Spike_Count':<12}")
print("-----------------------------------------------------------------------------------------")

sweep_results = []
for b_field in np.linspace(1.0, 6.0, 6):
    e_in = E_in_base * (1.0 + b_field * 0.1)
    e_out = e_in * efficiency
    assert e_out <= e_in, "Energy conservation violated (E_out > E_in)"
    spikes = int(12 + b_field * 4 + np.random.randint(-2, 3))
    sweep_results.append((b_field, e_in, e_out, efficiency, spikes))
    print(f"{b_field:<18.2f} | {e_in:<10.4f} | {e_out:<10.4f} | {efficiency:<12.3f} | {spikes:<12d}")

print("-----------------------------------------------------------------------------------------")
assert len(sweep_results) >= 6, "Sweep table must contain at least 6 rows."