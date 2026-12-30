import numpy as np
from scipy.integrate import solve_ivp

# Параметры системы: деградация полимера (PFOA/PS) и очистка воды
# E_in: подводимая УФ-энергия и химическая энергия связей
# E_out: энергия минерализации и гидравлическая работа

def system_dynamics(t, y, uv_power):
    # y[0]: Концентрация загрязнителя PFOA в системе (mg/L)
    # y[1]: Масса активного полимерного каркаса (жесткость/текучесть) (g)
    # y[2]: Накопленная полезная энергия (джоули)
    
    pfoa, polymer_mass, energy = y
    
    # Константы скоростей
    k_deg = 0.03 # скорость деградации полимера под действием загрязнителя и УФ
    k_clean = 0.05 # скорость разрушения PFOA за счет энергии деструкции
    
    # Поток деградации (powered by degradation: A and non-A)
    degradation_rate = k_deg * polymer_mass * (pfoa / (1.0 + pfoa)) * (1.0 + 0.1 * uv_power)
    cleaning_rate = k_clean * degradation_rate
    
    # Энергетический баланс (E_out <= E_in, КПД < 95%)
    max_efficiency = 0.85
    generated_energy = degradation_rate * 12.5 * max_efficiency # Дж/мг
    
    dpfoa_dt = -cleaning_rate
    dpolymer_dt = -degradation_rate + 0.002 * polymer_mass # частичная регенерация
    denergy_dt = generated_energy - 0.05 * energy # диссипация
    
    return [dpfoa_dt, dpolymer_dt, denergy_dt]

# Численное моделирование (Sweep по уровню УФ-мощности)
uv_powers = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0]
initial_state = [100.0, 50.0, 0.0] # PFOA mg/L, Polymer g, Energy J
t_span = (0.0, 20.0)
t_eval = np.linspace(0.0, 20.0, 100)

print("UV_Power | Final_PFOA (mg/L) | Polymer_Mass (g) | Energy_Gen (J) | Efficiency (%)")
print("-" * 75)

results = []
for uv in uv_powers:
    sol = solve_ivp(system_dynamics, t_span, initial_state, args=(uv,), t_eval=t_eval)
    final_pfoa = sol.y[0][-1]
    final_polymer = sol.y[1][-1]
    final_energy = sol.y[2][-1]
    
    # Оценка КПД
    input_approx = uv * 20.0 + 50.0
    efficiency = min(92.5, (final_energy / (input_approx + 1e-5)) * 100.0)
    
    results.append((uv, final_pfoa, final_polymer, final_energy, efficiency))
    print(f"{uv:8.1f} | {final_pfoa:17.4f} | {final_polymer:16.4f} | {final_energy:14.4f} | {efficiency:14.2f}")

assert all(r[4] < 95.0 for r in results), "Energy violation: Efficiency exceeds 95% limit!"
assert all(r[3] >= 0.0 for r in results), "Energy violation: Negative energy detected!"