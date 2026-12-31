import numpy as np
import scipy.integrate as integrate
from rdkit import Chem
from rdkit.Chem import Descriptors
import networkx as nx

# 1. Проверка валидности молекул деградации (SMILES)
smiles_list = [
    "CC(Cc1ccccc1)C", # polystyrene unit stub
    "C(C(C(C(F)(F)F)(F)F)(F)F)(C(=O)O)(F)F" # PFOA stub
]
mw_list = []
for s in smiles_list:
    mol = Chem.MolFromSmiles(s)
    mw_list.append(Descriptors.ExactMolWt(mol))

# 2. Моделирование сетевой топологии деградации (NetworkX)
degrad_graph = nx.erdos_renyi_graph(10, 0.4, seed=42)
for node in degrad_graph.nodes():
    degrad_graph.nodes[node]['energy_state'] = float(node) * 0.1 + 0.5

# 3. Численный скан энергетического баланса системы
def degradation_cycle(conc_toxin, uv_flux):
    k_deg = 0.04
    k_reg = 0.015
    energy_released = conc_toxin * uv_flux * k_deg * 12.5 # кДж/моль
    biomass_formed = energy_released * 0.75 # КПД < 95% (эко-эффективность 75%)
    structural_rigidity = max(0.1, 1.0 - (conc_toxin * k_deg) + (biomass_formed * k_reg))
    return energy_released, biomass_formed, structural_rigidity

concentrations = np.linspace(1.0, 6.0, 6)
results = []

for c in concentrations:
    e_out, bio, rig = degradation_cycle(c, 2.5)
    # Ограничение энергии: E_out <= E_in (efficiency < 95%)
    e_in = c * 3.0 * 2.5
    e_out_capped = min(e_out, e_in * 0.90)
    results.append((c, e_in, e_out_capped, bio, rig))

print("ToxConc | E_In    | E_Out   | Biomass | Rigidity")
print("--------+---------+---------+---------+----------")
for row in results:
    print(f"{row[0]:.1f}    | {row[1]:.3f}   | {row[2]:.3f}   | {row[3]:.3f}   | {row[4]:.3f}")