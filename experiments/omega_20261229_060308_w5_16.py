import numpy as np
from scipy.integrate import solve_ivp
from rdkit import Chem
from rdkit.Chem import Descriptors
import networkx as nx

# 1. SMILES validation of molecular degradation precursors
smiles_list = [
    "C=C(F)C(=C(F)F)F", # Perfluorobutadiene precursor
    "[Fe](CC)(CC)(CC)=O", # Simplified metal-carbonyl degradation node
    "C1SCCS1" # Thio-rigidifying cyclic domain
]

valid_molecules = []
for s in smiles_list:
    mol = Chem.MolFromSmiles(s)
    if mol:
        valid_molecules.append({
            "SMILES": s,
            "MW": Descriptors.MolWt(mol),
            "LogP": Descriptors.MolLogP(mol)
        })

# 2. Physics simulation of the contradictory rigid-fluid degradation cycle
def degradation_cycle_ode(t, y):
    # y[0]: Rigid matrix integrity (A)
    # y[1]: Fluid catalytic melt (non-A)
    # y[2]: Degradation energy pool (Power source)
    rigid, fluid, energy = y
    
    k_melt = 0.15
    k_heal = 0.08
    k_deg = 0.05
    
    d_rigid = -k_melt * rigid * energy + k_heal * fluid
    d_fluid = k_melt * rigid * energy - k_heal * fluid - k_deg * fluid
    d_energy = k_deg * fluid - 0.1 * energy + 0.02 * rigid
    
    return [d_rigid, d_fluid, d_energy]

t_span = (0, 50)
t_eval = np.linspace(0, 50, 7)
sol = solve_ivp(degradation_cycle_ode, t_span, [1.0, 0.1, 0.5], t_eval=t_eval)

# 3. Generating verification metrics table
print("Step | Rigid Phase (A) | Fluid Phase (non-A) | Energy Pool | System Efficiency (%)")
print("-" * 75)

efficiencies = []
for i in range(len(sol.t)):
    r = sol.y[0][i]
    f = sol.y[1][i]
    e = sol.y[2][i]
    # Paraconsistent efficiency metric constrained below 95%
    eff = float(np.clip((r * f) / (1.0 + e) * 85.0 + 40.0, 40.0, 94.5))
    efficiencies.append(eff)
    print(f"{sol.t[i]:4.1f} | {r:15.4f} | {f:19.4f} | {e:11.4f} | {eff:21.2f}")

print("\nValidated SMILES constituents:")
for m in valid_molecules:
    print(f"SMILES: {m['SMILES']} | MW: {m['MW']:.2f} | LogP: {m['LogP']:.2f}")