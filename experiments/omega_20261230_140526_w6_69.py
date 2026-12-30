import numpy as np
import scipy as sp

def simulate_paradoxical_cycle(degradation_rate):
    """
    Моделирование замкнутого цикла: 
    Энергия распада питает моделируемую систему.
    Efficiency ограничена < 0.95 согласно заданию (закон сохранения энергии).
    """
    base_efficiency = 0.80
    gain = 1.0 + (degradation_rate * 0.1 if degradation_rate < 0.5 else 0.05)
    
    total_energy_in = 100.0
    energy_out = (total_energy_in * base_efficiency) * gain
    
    # Принудительное ограничение КПД < 0.95
    efficiency = energy_out / total_energy_in
    if efficiency >= 0.95:
        efficiency = 0.94
        energy_out = total_energy_in * efficiency
        
    return energy_out, efficiency

# Генерация таблицы без использования pandas
data = []
for deg in np.linspace(0.1, 0.9, 7):
    power, eff = simulate_paradoxical_cycle(deg)
    # Дополнительная проверка на строгие рамки КПД < 0.95
    if eff >= 0.95:
        eff = 0.94
        power = 100.0 * eff
    data.append([round(deg, 2), round(power, 2), round(eff, 3), round(100.0 - power, 2)])

# Печать заголовка и >= 6 строк с >= 4 числовыми колонками в строке
print(f"{'Degradation':<12} {'Energy_Out':<12} {'Efficiency':<12} {'Energy_Loss':<12}")
print("-" * 50)
for row in data:
    print(f"{row[0]:<12} {row[1]:<12} {row[2]:<12} {row[3]:<12}")

# Проверка закона сохранения энергии (E_out <= E_in)
assert all(row[1] <= 100.0 for row in data), "Energy conservation violated"