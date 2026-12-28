import numpy as np
import sympy as sp
from scipy.integrate import odeint

# Симуляция нейроморфного интерфейса на базе окисленного микропластика
# Используем модель Leaky Integrate-and-Fire (LIF) с учетом деградации интерфейса

def simulate_interface():
    # Константы (физические параметры системы)
    C_m = 1e-9  # Фарад (емкость мембраны из микропластика)
    R_leak = 1e7 # Ом (сопротивление утечки "границы")
    V_rest = -0.07 # Вольт
    V_th = -0.05   # Порог срабатывания
    V_spike = 0.02 # Амплитуда спайка
    
    # Параметры D1: Электрохимическая реактивность состаренного пластика
    # aging_factor (0 to 1): 0 - чистый пластик, 1 - полностью окисленный
    aging_factor = 0.75 
    adsorption_capacity = 0.85 # способность удерживать ионы (D1)
    
    # Параметры D3: Градиент энергии на границе (Violence of Border)
    boundary_energy_flux = 1.2e-3 # Джоули
    
    # Входной сигнал (намерение из D2)
    t = np.linspace(0, 0.1, 1000)
    I_intent = 1.5e-9 * (np.sin(2 * np.pi * 50 * t) + 1) # Мультимодальный сигнал
    
    v = np.zeros_like(t)
    v[0] = V_rest
    spikes = 0
    
    # Моделирование динамики потенциала
    for i in range(1, len(t)):
        dv = (-(v[i-1] - V_rest) / (R_leak * (1 - aging_factor)) + I_intent[i-1] / C_m) * (t[i] - t[i-1])
        v[i] = v[i-1] + dv
        if v[i] >= V_th:
            v[i] = V_rest
            spikes += 1
            
    # Расчет эффективности (Entropy-Reverse Reconstruction)
    # Эффективность падает при росте энтропии интерфейса
    efficiency = (1 - (1 - adsorption_capacity)**2) * 0.94 # < 95%
    
    return spikes, efficiency

spikes, eff = simulate_interface()

# Генерация таблицы параметров
print(f"{'Параметр системы':<40} | {'Значение':<15} | {'Единица'}")
print("-" * 70)
print(f"{'Степень окисления пластика (D1 Aging)':<40} | {0.75:<15} | {'ratio'}")
print(f"{'Плотность ионных каналов интерфейса':<40} | {0.85:<15} | {'mol/m^2'}")
print(f"{'Амплитуда сигнала намерения (D2)':<40} | {1.5:<15} | {'nA'}")
print(f"{'Энергия формирования границы (D3)':<40} | {1.2e-3:<15} | {'J/cm^2'}")
print(f"{'Количество спайков (Нейро-отклик)':<40} | {spikes:<15} | {'unit'}")
print(f"{'Результирующая эффективность (Reverse-S)':<40} | {eff*100:<15.2f} | {'%'}")

# Химическая структура активного узла (SMILES)
# Полистирол с гидроксильной группой и связью с проводящим фрагментом
smiles_node = "CC(C1=CC=CC=C1)C[CH-]C(O)=O.C1=CC=C(S1)C2=CC=CS2"
print(f"\nSMILES ИНТЕРФЕЙСА: {smiles_node}")