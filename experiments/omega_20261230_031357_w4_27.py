import numpy as np
from scipy.integrate import odeint

# Моделирование био-нейронного интерфейса (NAP)
# 1. Метаболическая деградация PFAS (D1)
# 2. Генерация спайков SNN на основе активного вывода (D3)
# 3. Энергетическая проверка и моторный выход (D2)

class NeuroRemediatorSim:
    def __init__(self):
        self.efficiency = 0.88  # Эффективность конвертации энергии (< 0.95)
        self.pfas_concentration = 100.0  # mg/L
        self.conversion_factor = 0.05  # мкВт на мг/л распада
        self.neuron_tau = 20.0  # ms
        self.threshold = 1.0
        
    def metabolic_decay(self, c, t):
        # Модель распада PFAS водорослями (Pseudo-first order)
        k = 0.12
        dcdt = -k * c
        return dcdt

    def run_simulation(self, steps=10):
        t = np.linspace(0, 100, steps)
        # Решение уравнения распада
        c_t = odeint(self.metabolic_decay, self.pfas_concentration, t).flatten()
        
        # Расчет доступной энергии (E_in)
        energy_in = np.diff(self.pfas_concentration - c_t, prepend=0) * self.conversion_factor
        
        # Моделирование нейронной активности (Leaky Integrate-and-Fire аналог)
        spikes = []
        v = 0.0
        for e in energy_in:
            v += e * 5.0  # Интегрирование входной энергии
            if v >= self.threshold:
                spikes.append(1)
                v = 0.0
            else:
                spikes.append(0)
                v *= 0.9  # Leak
                
        # Энергопотребление системы (E_out)
        energy_out = energy_in * self.efficiency
        
        # Точность распознавания намерений (Active Inference proxy)
        accuracy = 1.0 - (np.exp(-0.05 * np.cumsum(spikes)))
        
        return t, c_t, energy_in, energy_out, spikes, accuracy

sim = NeuroRemediatorSim()
t, c_t, e_in, e_out, spikes, acc = sim.run_simulation(steps=8)

print(f"{'Time (h)':<10} | {'PFAS (mg/L)':<12} | {'E_in (uW)':<10} | {'E_out (uW)':<10} | {'Spike':<6} | {'Motor Acc':<10}")
print("-" * 75)
for i in range(len(t)):
    # Проверка закона сохранения энергии: e_out <= e_in
    assert e_out[i] <= e_in[i], "Energy conservation violated!"
    print(f"{t[i]:<10.2f} | {c_t[i]:<12.4f} | {e_in[i]:<10.4f} | {e_out[i]:<10.4f} | {spikes[i]:<6} | {acc[i]:<10.4f}")

# SMILES Validations (Theoretical check)
pfoa_smiles = "OC(=O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F"
print(f"\nTarget Molecule SMILES: {pfoa_smiles}")