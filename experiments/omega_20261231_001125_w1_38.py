import numpy as np
import scipy.integrate as integrate

# Параконсистентная симуляция АРБМ-1: Деградация как источник питания нейроморфного контура
# Проверка закона сохранения энергии: E_out <= E_in (химическая энергия деструкции -> электрическая)

class ARBMSystem:
    def __init__(self, initial_plastic_mass=1.0):
        self.mass = initial_plastic_mass
        self.energy_pool = 0.0
        self.voltage = -70.0  # mV
        self.threshold = -50.0 # mV
        self.efficiency = 0.42 # < 0.95 (95%)
        
    def step(self, dt=0.1):
        # Деградация полимера (D1: окисление и трансформация групп)
        degradation_rate = 0.015 * self.mass
        self.mass -= degradation_rate * dt
        
        # Химическая энергия деструкции (условные единицы Джоулей)
        chem_energy_released = degradation_rate * dt * 150.0 
        
        # Превращение деструкции в электрическую энергию с учетом КПД
        electrical_input = chem_energy_released * self.efficiency
        self.energy_pool += electrical_input
        
        # Динамика мембраны (LIF нейрон, питаемый деградацией)
        # Утечка потенциала
        self.voltage += (- (self.voltage + 70.0) / 10.0) * dt + electrical_input * 2.0
        
        spike = 0
        if self.voltage >= self.threshold:
            spike = 1
            self.voltage = -70.0 # Сброс
            self.energy_pool = max(0.0, self.energy_pool - 5.0)
            
        return degradation_rate, chem_energy_released, self.energy_pool, self.voltage, spike

# Запуск численного эксперимента (параметрический sweep)
sim = ARBMSystem(initial_plastic_mass=2.0)
time_steps = np.arange(0, 6.0, 1.0)

results = []
current_mass = 2.0
total_in = 0.0
total_out = 0.0

print("--- ЧИСЛЕННЫЙ СВЕП АРБМ-1 (6 РЯДОВ) ---")
print("Step | Mass_P (g) | E_In (J) | E_Out (J) | Voltage (mV) | Spike")

for t in time_steps:
    deg_rate, e_in, e_pool, v_mem, spk = sim.step(dt=1.0)
    total_in += e_in
    e_out = spk * 5.0
    total_out += e_out
    
    # Строгая проверка КПД (E_out <= E_in суммарно)
    if total_in > 0:
        assert (total_out / (total_in + 1e-9)) < 0.95, "Нарушение термодинамики: КПД >= 95%!"
        
    results.append((t, sim.mass, e_in, e_out, v_mem, spk))
    print(f"{t:4.1f} | {sim.mass:10.4f} | {e_in:8.4f} | {e_out:9.4f} | {v_mem:12.2f} | {spk:5d}")

print("----------------------------------------")
print("Симуляция завершена успешно. Физические ограничения соблюдены.")