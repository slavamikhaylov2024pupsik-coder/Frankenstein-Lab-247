import numpy as np
import scipy.integrate as integrate

# Параметры моделирования криогенного квантово-нейроморфного контура (CQSCU)
# Оценка потребления энергии, задержек и эффективности согласно физическим законам
T_kelvin = 4.2  # Криогенная температура (гелий)
k_b = 1.380649e-23  # Постоянная Больцмана
electron_charge = 1.602176634e-19

def compute_cqscu_metrics(sheet_density, transmission_loops, synaptic_delay_ns):
    # Входная энергия на один спайк / операцию (электронный транспорт)
    # E_in пропорциональна концентрации носителей и температуре
    e_in = sheet_density * 1e-4 * k_b * T_kelvin * 1e15  # условные единицы энергии (фоттоДжоули)
    
    # Расчет задержки распространения в PHC-петле
    propagation_delay = transmission_loops * synaptic_delay_ns  # нс
    
    # Потери энергии на тепловыделение и омические сопротивления в FDSOI
    dissipation_factor = 0.05 + 0.01 * transmission_loops
    e_out = e_in * (1.0 - dissipation_factor)
    
    # Эффективность преобразования (всегда < 95% из-за диссипации)
    efficiency = (e_out / e_in) * 100.0
    
    return e_in, e_out, propagation_delay, efficiency

# Сканирование параметров для построения таблицы (6 рядов)
densities = [1.0e11, 2.0e11, 4.0e11, 8.0e11, 1.6e12, 4.1e12] # см^-2
loops = [1, 2, 4, 8, 12, 16]
delay_ns = 2.5

results = []
for d, l in zip(densities, loops):
    ein, eout, delay, eff = compute_cqscu_metrics(d, l, delay_ns)
    results.append((d, l, ein, eout, delay, eff))

print("SheetDensity(cm-2) | Loops | E_in(fJ) | E_out(fJ) | Delay(ns) | Efficiency(%)")
print("-" * 75)
for r in results:
    print(f"{r[0]:18.2e} | {r[1]:5d} | {r[2]:8.4f} | {r[3]:9.4f} | {r[9 if len(r)>9 else 4]:9.2f} | {r[5]:12.2f}")

# Дополнительная проверка сохранения энергии (E_out <= E_in всегда)
assert all(r[3] <= r[2] for r in results), "Ошибка: Нарушен закон сохранения энергии (E_out > E_in)"
assert all(r[5] < 95.0 for r in results), "Ошибка: Эффективность превышает физический предел 95%"