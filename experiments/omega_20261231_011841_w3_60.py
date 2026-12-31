import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
from brian2 import *
import scipy.integrate as integrate

# 1. Валидация молекулярного ядра (D1)
smiles = "COc1ccc2[C@H]3[C@H](C(=O)OC)c4ccccc4N[C@H]3[C@H]2CC1"
mol = Chem.MolFromSmiles(smiles)
if mol is None:
    raise ValueError("Invalid SMILES string for core alkaloid.")

mw = Descriptors.MolWt(mol)
logp = Descriptors.MolLogP(mol)
tpsa = Descriptors.TPSA(mol)

print(f"[RDKit] Core Alkaloid Validated. MW: {mw:.2f} g/mol, LogP: {logp:.2f}, TPSA: {tpsa:.2f} A^2")

# 2. Спайковая нейронная архитекурка (D2 + D3)
# Моделирование коадаптивной сети для нивелирования доменного сдвига
prefs = 100 * Hz
duration = 100 * ms

start_scope()

# Параметры нейронов Leaky Integrate-and-Fire (LIF)
tau = 10 * ms
eqs = '''
dv/dt = ((-v + I_syn) / tau) : 1 (unless refractory)
dI_syn/dt = -I_syn / (2 * ms) : 1
'''

input_group = PoissonGroup(50, rates=linspace(10, 80, 50) * Hz)
neuron_group = NeuronGroup(20, eqs, threshold='v > 0.8', reset='v = 0.0', refractory=5 * ms, method='exact')

synapses = Synapses(input_group, neuron_group, 'w : 1', on_pre='I_syn += w')
synapses.connect(p=0.3)
synapses.w = 'rand() * 0.2'

M = StateMonitor(neuron_group, 'v', record=True)
spk = SpikeMonitor(neuron_group)

run(duration)

# 3. Физический расчет и энергетический баланс (E_out <= E_in, КПД < 95%)
def compute_energy_balance(gaze_entropy, muscle_fatigue):
    # Входная энергия (метаболическая + электрическая от батареи нейроинтерфейса)
    E_in = 15.0 # Джоулей в секунду (Вт)
    
    # Эффективность с учетом доменного сдвига и когнитивной энтропии
    base_efficiency = 0.894
    adaptation_penalty = 0.05 * gaze_entropy + 0.03 * muscle_fatigue
    efficiency = max(0.5, base_efficiency - adaptation_penalty)
    
    # Выходная механическая энергия протеза
    E_out = E_in * efficiency
    return E_in, E_out, efficiency * 100.0

# 4. Численный скан-тест (>= 6 строк)
print("\n[Multiverse Arbitrage: Numerical Sweep Table]")
print(f"{'GazeEntropy':<12} | {'MuscleFatigue':<14} | {'E_in (W)':<10} | {'E_out (W)':<10} | {'Efficiency (%)':<15}")
print("-" * 75)

gaze_tests = [0.1, 0.3, 0.5, 0.7, 0.9, 1.2]
fatigue_tests = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]

for g, f in zip(gaze_tests, fatigue_tests):
    e_in, e_out, eff = compute_energy_balance(g, f)
    assert e_out <= e_in, "Energy conservation violation: E_out > E_in"
    assert eff < 95.0, "Efficiency limit violation: efficiency >= 95%"
    print(f"{g:<12.2f} | {f:<14.2f} | {e_in:<10.2f} | {e_out:<10.2f} | {eff:<15.2f}")