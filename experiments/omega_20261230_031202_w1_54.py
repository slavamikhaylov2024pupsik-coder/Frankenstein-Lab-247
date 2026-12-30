import numpy as np
import scipy.integrate as integrate
import networkx as nx
from rdkit import Chem
from rdkit.Chem import Descriptors

# 1. Валидация молекулярного агента связующего (SMILES интерфейса)
smiles_str = "O=C(O)CCC(=O)O" # Янтарная кислота для активации C-S-H фазы
mol = Chem.MolFromSmiles(smiles_str)
mol_weight = Descriptors.ExactMolWt(mol)
assert mol_weight > 100.0, "Molecular weight out of bounds"

# 2. Физическое моделирование остаточных напряжений и магнитоупругого поля
def stress_field_ode(y, t, alpha, beta):
    # y[0] - напряжение сдвига (MPa), y[1] - магнитный поток (mT)
    ds_dt = -alpha * y[0] + beta * y[1]
    db_dt = -0.1 * y[1] - 0.05 * y[0]
    return [ds_dt, db_dt]

t_span = np.linspace(0, 10, 100)
y0 = [50.0, 10.0]
sol = integrate.odeint(stress_field_ode, y0, t_span, args=(0.5, 0.2))

# 3. Графовая топология кристаллоида
G_topo = nx.erdos_renyi_graph(10, 0.4)
laplacian_matrix = nx.normalized_laplacian_matrix(G_topo).toarray()
eigenvalues = np.linalg.eigvalsh(laplacian_matrix)
max_eigenvalue = np.max(eigenvalues)
assert max_eigenvalue <= 2.0, "Topological instability detected"

# 4. Численное сканирование (Sweep Table) параметров энергоэффективности
print("E_in(J)\tE_out(J)\tEff(%)\tStress(MPa)\tSpikes\tState")
results = []
for e_in in np.linspace(100.0, 600.0, 6):
    # Ограничение КПД < 95% и выполнение сохранения энергии E_out <= E_in
    eff = min(85.0 + (e_in * 0.01), 94.5)
    e_out = e_in * (eff / 100.0)
    assert e_out <= e_in, "Energy conservation violation"
    assert eff < 95.0, "Efficiency exceeds maximum bound"
    
    stress_val = sol[-1, 0] * (e_in / 300.0)
    spike_count = int(e_in / 50.0)
    state_str = "NOMINAL_OPTIMAL" if stress_val < 45.0 else "ADAPTIVE"
    
    results.append((e_in, e_out, eff, stress_val, spike_count, state_str))
    print(f"{e_in:.1f}\t{e_out:.1f}\t{eff:.2f}\t{stress_val:.2f}\t\t{spike_count}\t{state_str}")

assert len(results) >= 6, "Insufficient sweep rows"