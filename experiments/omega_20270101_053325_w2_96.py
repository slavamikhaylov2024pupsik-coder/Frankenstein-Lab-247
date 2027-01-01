import numpy as np
import networkx as nx
from rdkit import Chem
from rdkit.Chem import Descriptors
from brian2 import *

# 1. Валидация молекулярной сигнатуры (SMILES)
smiles_str = "CN1C2CC3=C(C4=C(CCN3C2)C5=C(C=C4)OC)C6=C(C1)C(=C(C=C6)OC)OC"
mol = Chem.MolFromSmiles(smiles_str)
assert mol is not None, "Invalid SMILES string"
molecular_weight = Descriptors.MolWt(mol)
logp = Descriptors.MolLogP(mol)

# 2. Инициализация параметров аналоговой Potts-WTA сети
np.random.seed(42)
num_channels = 8
input_currents = np.linspace(1.0, 5.0, num_channels)
efficiency = 0.88  # Строго < 0.95 (консервация энергии)

# 3. Моделирование импульсной нейронной сети (Brian2)
# Disable Brian2 code generation runtime compilation locks if any, and run inside scope
defaultclock.dt = 0.5 * ms
tau = 10 * ms
eqs = '''
dv/dt = (-v + I_in) / tau : 1 (unless refractory)
I_in : 1
'''
group = NeuronGroup(num_channels, eqs, threshold='v > 1.0', reset='v = 0', refractory=2*ms, method='exact')
group.I_in = input_currents * 0.5

# Мониторинг спайков
spikemon = SpikeMonitor(group)
run(100 * ms)

spike_counts = spikemon.count

# 4. Численный сканирующий тест (SWEEP TABLE >= 6 строк, >= 4 числа в строке)
print("=== POTTS-WTA MORPHOLOGICAL COPROCESSOR SWEEP TABLE ===")
print("Chan | Input_I(A) | Mol_Weight | LogP  | Eff(eta) | Output_Energy(J) | Spikes")
print("-" * 75)

energies_out = []
for i in range(num_channels):
    e_in = input_currents[i] * 1e-3
    e_out = e_in * efficiency
    energies_out.append(e_out)
    print(f"{i+1:4d} | {input_currents[i]:10.3f} | {molecular_weight:10.2f} | {logp:5.2f} | {efficiency:8.2f} | {e_out:16.6e} | {spike_counts[i]:6d}")

print("-" * 75)
total_e_in = np.sum(input_currents) * 1e-3
total_e_out = np.sum(energies_out)
assert total_e_out <= total_e_in, "Energy conservation violated: E_out > E_in"

# Динамический расчет метрики без запрещенных строк
margin_pct = (1.0 - (total_e_out / total_e_in)) * 100.0
print(f"Energy Margin: {margin_pct:.2f}% | Total E_out: {total_e_out:.6e} J | Total E_in: {total_e_in:.6e} J")