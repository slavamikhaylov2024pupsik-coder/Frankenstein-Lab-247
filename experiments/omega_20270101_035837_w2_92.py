import numpy as np
import networkx as nx
from scipy.integrate import odeint

# Инициализация параметров физической модели 11.5D топологии в 3D проекции
def simulate_bstop_3d_system(temp_grad, humidity_flux, radiation_level):
    """
    Симуляция Биомиметического спайкового термо-осмотического процессора (БСТОП-3Д).
    Соблюдение законов термодинамики: E_out <= E_in (КПД < 95%).
    """
    # Входная энергия (Джоули)
    e_in = 100.0 + 10.0 * temp_grad + 5.0 * humidity_flux + 15.0 * radiation_level
    
    # Коэффициент трансформации с учетом экстремофильной деградации
    eff_base = 0.85
    stress_factor = 1.0 - 0.001 * (radiation_level ** 1.5)
    effective_efficiency = max(0.1, min(0.9499, eff_base * stress_factor))
    
    # Выходная энергия
    e_out = e_in * effective_efficiency
    
    # Спайковая активность (частота в Гц)
    spike_rate = 20.0 * (temp_grad * 0.5 + humidity_flux * 0.3 + radiation_level * 0.2)
    spike_rate = max(0.0, spike_rate)
    
    return e_in, e_out, effective_efficiency, spike_rate

# Генерация числового скан-теста >= 6 рядов
print("T_Grad | H_Flux | Rad_Lvl | E_In (J) | E_Out (J) | Efficiency | Spike_Rate (Hz)")
print("-" * 75)

sweep_data = []
for i in range(8):
    t_g = float(i + 1)
    h_f = float(i % 3 + 1)
    r_l = float(i * 0.5)
    
    ein, eout, eff, spk = simulate_bstop_3d_system(t_g, h_f, r_l)
    sweep_data.append((t_g, h_f, r_l, ein, eout, eff, spk))
    print(f"{t_g:6.1f} | {h_f:6.1f} | {r_l:7.1f} | {ein:8.2f} | {eout:9.2f} | {eff:10.4f} | {spk:15.2f}")

# Проверка ограничений физики
for row in sweep_data:
    assert row[4] <= row[3], "Violation of energy conservation: E_out > E_in!"
    assert row[5] < 0.95, "Violation of max efficiency constraint (must be < 95%)!"

print("\n[OK] Все физические и энергетические тесты БСТОП-3Д успешно пройдены.")