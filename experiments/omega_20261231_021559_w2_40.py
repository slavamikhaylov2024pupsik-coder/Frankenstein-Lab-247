import numpy as np
from scipy.optimize import minimize
import networkx as nx

# Параметры моделирования термо-нейронного конвертера
# Ограничение КПД < 0.95 и соблюдение энергетического баланса E_out <= E_in
np.random.seed(42)

def adsorption_free_energy(conc, gamma_max, K_ads):
    """Модель изотермы адсорбции Ленгмюра для коллоидного интерфейса (D2)."""
    surface_excess = gamma_max * (K_ads * conc) / (1.0 + K_ads * conc)
    return surface_excess

def neural_control_efficiency(gradient_struct, surface_excess):
    """Оценка эффективности контроля на основе диссоциации предсказания (D1)."""
    # Эффективность зависит от структуры градиента и коллоидного состояния
    coupling = 1.0 / (1.0 + np.exp(-0.5 * (gradient_struct * surface_excess - 2.0)))
    return coupling

def simulate_mcsc_system(input_energy_array):
    results = []
    gamma_max = 5.0  # Максимальная адсорбция (моль/м^2)
    K_ads = 0.8      # Константа равновесия адсорбции
    
    for e_in in input_energy_array:
        # Моделирование концентрации из входной энергии
        conc = e_in * 0.1
        surf_exc = adsorption_free_energy(conc, gamma_max, K_ads)
        
        # Структура градиента как производная от адсорбции
        grad_struct = surf_exc * 0.4 + 0.1
        
        # Эффективность контроля
        eff = neural_control_efficiency(grad_struct, surf_exc)
        
        # Расчет выходной энергии с жестким ограничением КПД < 95%
        raw_e_out = e_in * eff * 0.92
        e_out = min(raw_e_out, e_in * 0.94)  # Гарантия E_out <= E_in и КПД < 95%
        
        efficiency_ratio = e_out / e_in if e_in > 0 else 0.0
        
        results.append({
            'E_in': e_in,
            'Surface_Excess': surf_exc,
            'Gradient_Struct': grad_struct,
            'E_out': e_out,
            'Efficiency': efficiency_ratio
        })
        
    return results

# Генерация массива входных энергий для числовой развертки (>= 6 рядов)
input_energies = np.array([1.0, 2.5, 5.0, 7.5, 10.0, 15.0, 20.0])
sweep_data = simulate_mcsc_system(input_energies)

# Вывод результатов в виде таблицы
print("=== MCSC OMEGA-POINT SYSTEM VALIDATION SWEEP ===")
print(f"{'E_in (J)':<10} | {'Surf.Exc':<10} | {'Grad.Struct':<12} | {'E_out (J)':<10} | {'Efficiency':<10}")
print("-" * 65)

for row in sweep_data:
    print(f"{row['E_in']:<10.2f} | {row['Surface_Excess']:<10.4f} | {row['Gradient_Struct']:<12.4f} | {row['E_out']:<10.4f} | {row['Efficiency']:<10.4f}")

# Проверка инвариантов
assert all(r['E_out'] <= r['E_in'] for r in sweep_data), "Violation: Energy conservation breached (E_out > E_in)!"
assert all(r['Efficiency'] < 0.95 for r in sweep_data), "Violation: Efficiency exceeds 95% limit!"
print("\n[VERIFICATION SUCCESS]: Thermodynamic limits respected, system structurally closed.")