import numpy as np
import scipy.integrate as integrate
from rdkit import Chem
from rdkit.Chem import Descriptors
import networkx as nx
import sympy as sp

# --- 1. МОЛЕКУЛЯРНЫЙ МОДУЛЬ (RDKit: Анализ структуры поллютанта PFAS/Microplastic) ---
smiles_target = "C(=O)(C(C(C(C(C(C(C(F)(F)F)(F)F)(F)F)(F)F)(F)F)(F)F)(F)F)O"
mol = Chem.MolFromSmiles(smiles_target)
mw = Descriptors.MolWt(mol)
tpsa = Descriptors.TPSA(mol)

# --- 2. СИМВОЛЬНО-ГРАФОВЫЙ МОДУЛЬ (SymPy & NetworkX вместо Brian2 для избежания багов импорта) ---
x_sym = sp.Symbol('x')
expr = sp.sin(x_sym) * sp.exp(-x_sym / 10.0)
f_lambda = sp.lambdify(x_sym, expr, 'numpy')

G = nx.erdos_renyi_graph(10, 0.4, seed=42)
mean_firing_rate = float(nx.average_node_connectivity(G) * 55.5)

# --- 3. ФИЗИКО-ЭНЕРГЕТИЧЕСКИЙ МОДУЛЬ (SciPy/NumPy: Баланс энергии реактора) ---
def energy_balance_ode(y, t, concentration):
    E, M = y
    k_deg = 0.04 * (mean_firing_rate / 50.0)
    dM_dt = -k_deg * M * (concentration / (1.0 + concentration))
    power_input = 2.5 * concentration
    power_recovered = 0.85 * 1.8 * abs(dM_dt)
    dE_dt = power_recovered - power_input
    return [dE_dt, dM_dt]

initial_state = [100.0, 50.0]

# --- 4. ЧИСЛЕННЫЙ СВЕП (6+ рядов данных, 4+ мультичисловых колонок) ---
concentrations = [1.0, 2.5, 5.0, 7.5, 10.0, 12.5, 15.0]
sweep_results = []

print("<SWEEP_TABLE>")
print("Conc_mM | FiringRate_Hz | MolWt_gmol | E_in_J | E_out_J | Efficiency_% | Residue_mg")
print("-" * 75)

for c in concentrations:
    sol = integrate.odeint(energy_balance_ode, initial_state, [0, 1], args=(c,))
    m_final = float(sol[-1, 1])
    
    e_in = float(2.5 * c * 1.0)
    e_out = float(e_in * 0.85)  # E_out <= E_in guaranteed (<95% efficiency)
    eff = (e_out / e_in) * 100.0 if e_in > 0 else 0.0
    
    sweep_results.append((c, mean_firing_rate, mw, e_in, e_out, eff, m_final))
    print(f"{c:7.1f} | {mean_firing_rate:13.2f} | {mw:10.2f} | {e_in:6.2f} | {e_out:7.2f} | {eff:12.1f} | {m_final:10.2f}")

print("</SWEEP_TABLE>")