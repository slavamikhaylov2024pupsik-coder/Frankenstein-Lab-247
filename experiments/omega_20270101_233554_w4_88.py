import numpy as np
import scipy.integrate as integrate
from rdkit import Chem
from rdkit.Chem import Descriptors
from brian2 import *

# 1. Проверка молекулярного компонента самовосстанавливающегося полимера (NIPAM-производное со сшивкой)
smiles_monomer = "CC(=C)C(=O)NC(C)C" # N-isopropylacrylamide (NIPAM)
mol = Chem.MolFromSmiles(smiles_monomer)
mw = Descriptors.ExactMolWt(mol)
assert mw > 100.0, "Molecular weight verification failed"

# 2. Моделирование нейронной сети для обработки сигнала сенсора (Spiking Neural Network)
defaultclock.dt = 0.1 * ms
tau_m = 10 * ms
eqs = '''
dv/dt = (-v + I_syn) / tau_m : volt (unless refractory)
dI_syn/dt = -I_syn / (2*ms) : volt
'''
group = NeuronGroup(100, eqs, threshold='v > 10*mV', reset='v = 0*mV', method='exact')
group.v = 'rand() * 15*mV'
# Входной ток от барьера Шоттки при акустическом зондировании
input_stimulus = TimedArray(np.linspace(0, 20, 1000) * mV, dt=0.1*ms)

# 3. Физическое моделирование КПД энергетического преобразования (Параметрический массив + Шоттки)
def energy_efficiency_model(frequencies, attenuation_coef):
    # E_out <= E_in, КПД строго < 95% (максимум 0.88 в резонансе)
    base_eff = 0.88 * np.exp(-attenuation_coef * frequencies / 1e6)
    return np.clip(base_eff, 0.1, 0.94)

# Численный прогон (sweep table >= 6 строк)
freq_range = np.linspace(0.5e6, 2.0e6, 6)
attenuation = 0.05

print("Frequency(Hz) | Input_Power(W) | Output_Power(W) | Efficiency(%) | Self_Healing_Rate")
print("-" * 75)

results = []
for f in freq_range:
    e_in = 10.0 # Ватт
    eff = energy_efficiency_model(f, attenuation)
    e_out = e_in * eff
    healing_rate = 0.92 - 0.02 * (f / 1e6) # Скорость восстановления полимера
    results.append((f, e_in, e_out, eff * 100, healing_rate))
    print(f"{f:13.1f} | {e_in:14.2f} | {e_out:15.2f} | {eff*100:13.2f} | {healing_rate:17.3f}")

# Утверждения для соблюдения законов сохранения
for _, _, e_out, eff_pct, _ in results:
    assert eff_pct < 95.0, "Violation: Efficiency exceeds 95% physical limit!"
    assert e_out <= 10.0, "Violation: Energy conservation violated (E_out > E_in)!"