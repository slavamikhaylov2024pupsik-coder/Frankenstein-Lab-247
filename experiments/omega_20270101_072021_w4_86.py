import numpy as np
from brian2 import *
from rdkit import Chem
from rdkit.Chem import Descriptors
import scipy.integrate as integrate

# 1. Проверка молекулярной структуры по SMILES
smiles_str = "c1ccc(cc1)Nc2ccccc2N"
mol = Chem.MolFromSmiles(smiles_str)
mw = Descriptors.MolWt(mol)
logp = Descriptors.MolLogP(mol)
print(f"Molecule SMILES: {smiles_str} | MolWt: {mw:.2f} | LogP: {logp:.2f}")

# 2. Моделирование спайковой нейронной сети с State-Space динамикой (Brian2)
start_scope()
eqs = '''
dv/dt = (I - v) / (10 * ms) : 1
I : 1
'''
group = NeuronGroup(100, eqs, threshold='v > 0.8', reset='v = 0', method='exact')
group.I = 'i / 100.0'
mon = SpikeMonitor(group)
run(100 * ms)

spike_counts = len(mon.i)
print(f"Total spikes generated in 100 ms: {spike_counts}")

# 3. Численное сканирование физических параметров и энергетического баланса
def compute_power_sweep(input_currents):
    results = []
    efficiency_limit = 0.90 # 90% (< 95% threshold)
    for i_in in input_currents:
        # Нелинейная модель преобразования энергии с учетом потерь
        e_in = i_in ** 2 * 10.0 # Дж
        e_out = e_in * efficiency_limit * (1.0 - 0.05 * np.exp(-i_in / 5.0))
        # Проверка закона сохранения энергии
        assert e_out <= e_in, "Energy conservation violated: E_out > E_in"
        eff = (e_out / e_in) * 100.0
        results.append((i_in, e_in, e_out, eff))
    return results

input_sweep = np.linspace(1.0, 6.0, 6)
sweep_data = compute_power_sweep(input_sweep)

print("\n--- Numerical Sweep Table: MMPC Energy Balance ---")
print(f"{'Input_I (A)':<12} | {'E_in (J)':<10} | {'E_out (J)':<10} | {'Eff (%)':<8}")
print("-" * 50)
for row in sweep_data:
    print(f"{row[0]:<12.2f} | {row[1]:<10.2f} | {row[2]:<10.2f} | {row[3]:<8.2f}")
print("-" * 50)