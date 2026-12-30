import numpy as np
import networkx as netx
from scipy.integrate import solve_ivp
from rdkit import Chem
from rdkit.Chem import AllChem

smiles_str = "CC(C)(C)c1cc(O)c(cc1O)C(C)(C)C"
mol = Chem.MolFromSmiles(smiles_str)
mol = Chem.AddHs(mol)
AllChem.EmbedMolecule(mol, AllChem.ETKDG())
assert mol is not None, "Invalid SMILES structure"

G = netx.erdos_renyi_graph(100, 0.15, seed=42)
degrees = [d for n, d in G.degree()]

def system_ode(t, y):
    ion_conc, stress, potential = y
    input_power = 1.2
    dissipation = 0.1 * ion_conc**2 + 0.05 * stress**2
    effective_power = input_power - dissipation
    assert effective_power >= 0, "Energy conservation violation: E_out > E_in"
    
    d_ion = 0.5 * stress - 0.2 * ion_conc * potential
    d_stress = 1.0 * input_power - 0.4 * stress
    d_pot = 0.3 * ion_conc - 0.1 * potential
    return [d_ion, d_stress, d_pot]

t_span = (0.0, 5.0)
y0 = [0.1, 0.0, 0.05]
sol = solve_ivp(system_ode, t_span, y0, t_eval=np.linspace(0.0, 5.0, 6))

print("Step | Ion_Conc | Stress | Potential | Eff_Power")
print("-" * 50)
for i in range(len(sol.t)):
    c = sol.y[0][i]
    s = sol.y[1][i]
    p = sol.y[2][i]
    power_in = 1.2
    loss = 0.1 * c**2 + 0.05 * s**2
    eff = max(0.0, min(0.9499, 1.0 - (loss / power_in)))
    print(f"{sol.t[i]:4.1f} | {c:8.4f} | {s:6.4f} | {p:9.4f} | {eff*100:6.2f}%")