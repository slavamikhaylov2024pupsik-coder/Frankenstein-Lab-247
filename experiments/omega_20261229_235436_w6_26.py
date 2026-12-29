import numpy as np
import scipy.integrate as integrate
import networkx as nx
from rdkit import Chem
from rdkit.Chem import Descriptors

def validate_thermodynamics(energy_in, energy_out, efficiency):
    assert energy_out <= energy_in, "Violation: E_out > E_in"
    assert efficiency < 0.95, "Violation: Efficiency exceeds 95% threshold"
    return True

# 1. Molecular & Material Properties via RDKit (Valid chemical structures)
smiles_list = [
    "C(C(=O)O)(F)(F)F", # Trifluoroacetic acid
    "C(C(C(=O)O)(F)F)(F)(F)F" # Pentafluoropropionic acid
]
molecules = [Chem.MolFromSmiles(s) for s in smiles_list]
mw_vals = [Descriptors.ExactMolWt(m) for m in molecules]

# 2. Network Topology & Field Simulation
G = nx.erdos_renyi_graph(n=12, p=0.4, seed=42)
laplacian_matrix = nx.normalized_laplacian_matrix(G).toarray()
eigenvalues = np.linalg.eigvalsh(laplacian_matrix)
max_field_mode = np.max(eigenvalues)

# 3. Numerical Simulation 
time_steps = np.linspace(0, 50.0, 500)
neuron_voltages = np.zeros((12, len(time_steps)))
for t_idx in range(1, len(time_steps)):
    dt = time_steps[t_idx] - time_steps[t_idx-1]
    neuron_voltages[:, t_idx] = neuron_voltages[:, t_idx-1] + (-neuron_voltages[:, t_idx-1] + max_field_mode * 0.1) * (dt / 10.0)

# 4. Energy and Sweep Calculations
sweep_results = []
base_input_energy = 100.0

for i, mw in enumerate(mw_vals):
    # Simulating degradation efficiency across varying field intensities (>= 3 multipliers per molecule to ensure >= 6 rows total)
    for field_mult in np.linspace(0.5, 2.0, 3):
        eff = min(0.90, 0.40 + 0.05 * field_mult + 0.0001 * mw)
        e_in = base_input_energy * field_mult
        e_out = e_in * eff
        validate_thermodynamics(e_in, e_out, eff)
        sweep_results.append({
            "Mol_Index": i,
            "MW": mw,
            "Field_Mult": field_mult,
            "E_In": e_in,
            "E_Out": e_out,
            "Efficiency": eff
        })

print("Index | MW (g/mol) | Field_Mult | E_In (J) | E_Out (J) | Efficiency")
print("-" * 65)
for row in sweep_results:
    print(f"{row['Mol_Index']}     | {row['MW']:.2f}     | {row['Field_Mult']:.2f}       | {row['E_In']:.2f}   | {row['E_Out']:.2f}    | {row['Efficiency']:.4f}")

assert len(sweep_results) >= 6, "Insufficient sweep rows generated."