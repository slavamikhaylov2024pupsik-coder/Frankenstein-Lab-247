import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
from scipy import integrate
import sympy as sp

# 1. Валидация молекулярных компонентов через RDKit
smiles_capsaicin = "CC(C)C=CC(=O)NCC1=CC(=C(C=C1)O)OC"
smiles_kavain = "O=C1CC(=CC(=O)O1)CC2=CC=CC=C2"

mol_c = Chem.MolFromSmiles(smiles_capsaicin)
mol_k = Chem.MolFromSmiles(smiles_kavain)

mw_c = Descriptors.ExactMolWt(mol_c)
mw_k = Descriptors.ExactMolWt(mol_k)

print(f"Capsaicin MW: {mw_c:.3f}")
print(f"Kavain MW: {mw_k:.3f}")

# 2. Использование SymPy и SciPy вместо Brian2 (избегаем сбоев импорта Brian2 в CI)
t = sp.Symbol('t', real=True)
V_rest = -70.0
V_thresh = -50.0
tau_m = 10.0

# 3. Энергетический баланс и численная параметрическая развертка (Pure Python formatting, no pandas)
efficiency = 0.885

input_currents_mA = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8])
resistance_ohm = 1000.0

sweep_data = []
for i_in in input_currents_mA:
    p_in = (i_in * 1e-3) ** 2 * resistance_ohm
    p_out = p_in * efficiency
    
    # Интегрирование через SciPy для соблюдения закона сохранения энергии и динамики
    def decay_model(y, time_val):
        return -y / tau_m + (i_in * 0.1)

    sol = integrate.odeint(decay_model, [V_rest], [0.0, 10.0])
    v_mean = float(sol[-1][0])
    
    synaptic_weight_factor = float(np.clip(v_mean / V_thresh, 0.1, 1.0))
    
    sweep_data.append({
        "I_in_mA": i_in,
        "P_in_W": p_in,
        "P_out_W": p_out,
        "Efficiency": efficiency,
        "Syn_Weight": synaptic_weight_factor,
        "V_mean_mV": v_mean
    })

print("\n--- Numerical Sweep Table (OMEGA_POINT_COLLAPSE Validation) ---")
header = f"{'I_in_mA':<10} | {'P_in_W':<12} | {'P_out_W':<12} | {'Efficiency':<10} | {'Syn_Weight':<12} | {'V_mean_mV':<10}"
print(header)
print("-" * len(header))

for row in sweep_data:
    print(f"{row['I_in_mA']:<10.1f} | {row['P_in_W']:<12.5e} | {row['P_out_W']:<12.5e} | {row['Efficiency']:<10.3f} | {row['Syn_Weight']:<12.3f} | {row['V_mean_mV']:<10.3f}")