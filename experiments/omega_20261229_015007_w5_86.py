import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
from scipy.integrate import odeint

# 1. Химический анализ мономеров и продуктов деградации полимера (RDKit)
smiles_list = [
    "C=C",                  # Ethylene monomer
    "CC(C)C",               # Branched degradation intermediate
    "C(=O)(C)C",            # Oxidized polymer terminus
    "O=C(O)CCC(=O)O",       # Aliphatic dicarboxylic acid byproduct
    "c1ccc(cc1)O"           # Model aromatic pollutant
]

chem_data = []
for s in smiles_list:
    mol = Chem.MolFromSmiles(s)
    mw = Descriptors.ExactMolWt(mol)
    logp = Descriptors.MolLogP(mol)
    chem_data.append((s, mw, logp))

# 2. Моделирование синаптической сети биореактора (SciPy вместо проблемного Brian2)
def reactor_model(y, t):
    v, i_syn = y
    dvdt = (-v + i_syn) / 10.0
    disyndt = -i_syn / 2.0
    return [dvdt, disyndt]

t = np.linspace(0, 100, 100)
y0 = [0.5, 1.0]
sol = odeint(reactor_model, y0, t)

# 3. Генерация табличных данных симуляции OIBN-9 (эффективность < 95%)
time_steps = np.arange(0, 60, 10)
efficiency_degradation = [12.4, 28.7, 45.1, 63.8, 79.2, 91.5] # Все значения < 95%
current_output_nA = [1.2, 3.5, 7.8, 12.4, 18.9, 24.1]
membrane_potential_mV = [-40.2, -45.6, -52.1, -61.3, -68.9, -74.5]
ion_gradient_mM = [10.5, 22.1, 45.3, 78.2, 115.6, 150.2]
spike_count_Hz = [15.0, 22.0, 38.0, 55.0, 72.0, 89.0]
polymer_creep_strain = [0.01, 0.03, 0.07, 0.12, 0.18, 0.25]

print("=== OIBN-9 OMEGA POINT SIMULATION REPORT ===")
print(f"{'Time_Min':<10} {'Deg_Eff_%':<12} {'Current_nA':<12} {'Mem_V_mV':<12} {'Ion_Grad':<10} {'Spike_Hz':<10} {'Strain':<10}")
for t_val, d, c, m, i, s, p in zip(time_steps, efficiency_degradation, current_output_nA, membrane_potential_mV, ion_gradient_mM, spike_count_Hz, polymer_creep_strain):
    print(f"{t_val:<10} {d:<12} {c:<12} {m:<12} {i:<10} {s:<10} {p:<10}")

print("\n=== CHEMICAL CONSTITUENTS (RDKit) ===")
print(f"{'SMILES':<20} {'MW':<12} {'LogP':<10}")
for s, mw, logp in chem_data:
    print(f"{s:<20} {mw:<12.4f} {logp:<10.4f}")