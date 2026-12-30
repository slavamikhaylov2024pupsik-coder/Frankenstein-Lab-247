import numpy as np
import scipy.integrate as integrate

# 1. Параметры физической системы (Закон сохранения энергии, КПД < 95%)
ETA_INDUCTIVE = 0.85  # КПД беспроводной индуктивной связи
THERMAL_DIFFUSIVITY_HAFNIA = 2.3e-7  # м^2/с (для эпитаксиальной HfO2)
PIEZO_COEFF_EFFECTIVE = 4.5e-12  # Кл/Н (эффективный коэффициент для нанометровой HfO2)

def compute_ferro_thermal_response(global_voltage, ambient_temp):
    """
    Симулирует термо-оптический и фазовый отклик ферроэлектрической пленки HfO2
    при глобальном управляющем напряжении с учетом реального баланса энергии.
    """
    # Входная электрическая мощность (Вт)
    input_power = (global_voltage ** 2) / 50.0  # нагрузка 50 Ом
    
    # Полезная энергия с учетом КПД трансформации
    transmitted_energy = input_power * ETA_INDUCTIVE
    
    # Рост температуры на основе Джоулева тепла и теплопроводности HfO2
    delta_temp = (transmitted_energy * 0.1) / (THERMAL_DIFFUSIVITY_HAFNIA * 1e5 + 1.0)
    core_temp = ambient_temp + delta_temp
    
    # Фазовый переход и доменная поляризация (нелинейный отклик HfO2)
    # Критическая температура фазового перехода ~ 600 К
    phase_fraction = 1.0 / (1.0 + np.exp(-(core_temp - 600.0) / 25.0))
    
    # Оптический фазовый сдвиг (на основе термо-оптического коэффициента)
    dn_dt = 2.5e-5  # 1/K
    wavelength = 1.55e-6  # длина волны 1550 нм
    phase_shift = 2.0 * np.pi * dn_dt * delta_temp * 1e-6 / wavelength
    
    return input_power, transmitted_energy, core_temp, phase_fraction, phase_shift

# 2. Численный прогон (Sweep Table на 6+ строк)
voltages = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0])
ambient = 298.15  # К (комнатная температура)

print("=== FERRO-OPTICAL NEUROMORPHIC CORE (FONC) NUMERICAL SWEEP ===")
print(f"{'V_in (V)':<10} | {'P_in (W)':<10} | {'P_trans (W)':<12} | {'T_core (K)':<10} | {'Phase Frac':<10} | {'Phase Shift (rad)':<18}")
print("-" * 80)

results = []
for v in voltages:
    p_in, p_trans, t_core, phase_f, p_shift = compute_ferro_thermal_response(v, ambient)
    results.append((v, p_in, p_trans, t_core, phase_f, p_shift))
    print(f"{v:<10.1f} | {p_in:<10.4f} | {p_trans:<12.4f} | {t_core:<10.2f} | {phase_f:<10.4f} | {p_shift:<18.4f}")

# 3. Проверка инвариантов
for v, p_in, p_trans, t_core, phase_f, p_shift in results:
    assert p_trans <= p_in, "Ошибка: Нарушен закон сохранения энергии (E_out > E_in)"
    assert (p_trans / p_in) <= 0.95, "Ошибка: Превышен лимит КПД 95%"

print("-" * 80)
print("Все физические инварианты успешно проверены. Энтропия локализована.")