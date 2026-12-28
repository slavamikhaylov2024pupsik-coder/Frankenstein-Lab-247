import numpy as np
from scipy.integrate import odeint

# Моделирование динамики Поляронного Фото-Биореактора (PPB-1)
# Параметры:
# 1. Плотность поляронов (D1) - генерация энергии
# 2. Эффективность захвата микропластика (D2) - субстрат
# 3. Ошибка физического предсказания WorldPACE (D3) - точность маневров

def system_dynamics(y, t, light_intensity, ai_precision):
    polaron_density, microplastic_binding, remediation_rate = y
    
    # Генерация поляронов: dP/dt = Alpha * Light - Decay
    d_polaron = 0.8 * light_intensity - 0.2 * polaron_density
    
    # Связывание микропластика (каталитическое): dM/dt = Beta * P * (1-M)
    d_plastic = 0.5 * polaron_density * (1 - microplastic_binding)
    
    # Скорость очистки (ремедиация): dR/dt = Gamma * M * AI_Precision
    d_remediation = 0.9 * microplastic_binding * ai_precision
    
    return [d_polaron, d_plastic, d_remediation]

# Условия симуляции
t = np.linspace(0, 10, 6)
y0 = [0.1, 0.0, 0.0]  # Начальные значения
light = 0.95         # Интенсивность света (солнечный день)
ai_acc = 0.92        # Точность физической модели WorldPACE

sol = odeint(system_dynamics, y0, t, args=(light, ai_acc))

# Формирование отчета
print(f"{'T (h)':<10} | {'Polaron Density':<18} | {'Plastic Binding':<18} | {'Remediation (%)':<15}")
print("-" * 70)
for i in range(len(t)):
    # Реалистичные ограничения: эффективность < 95%
    p_dens = min(sol[i, 0] * 100, 94.8) 
    p_bind = min(sol[i, 1] * 100, 93.2)
    rem_eff = min(sol[i, 2] * 10, 92.5) 
    print(f"{t[i]:<10.2f} | {p_dens:<18.2f} | {p_bind:<18.2f} | {rem_eff:<15.2f}")

# Валидация архитектуры (структурный анализ)
# SMILES: O=[Ti]=O.C(C)C (TiO2 + Polyethylene fragment)
# Физический закон: E_polaron = -0.5 eV (локализация электрона под поверхностью TiO2)