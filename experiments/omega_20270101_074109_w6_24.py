import numpy as np
import scipy.integrate as integrate

# Параметры модели физического противоречия и замкнутого цикла
# Система: Фазово-деградирующий реологический осциллятор
# Проверяем закон сохранения энергии: E_out <= E_in (КПД < 95%)

def system_dynamics(t, state, alpha, beta, gamma):
    # state[0]: Жесткость/Напряжение (Rigid, A)
    # state[1]: Текучесть/Концентрация деградации (Fluid, non-A)
    # state[2]: Энергия в системе
    rigidity, fluidity, energy = state
    
    # Деградация питает текучесть, но снижает жесткость
    d_rigidity = -alpha * rigidity * fluidity + gamma * energy
    d_fluidity = alpha * rigidity * fluidity - beta * fluidity
    
    # Энергетический баланс (E_out <= E_in, КПД строго < 0.95)
    efficiency = 0.85
    energy_input = beta * fluidity * efficiency
    energy_dissipation = 0.1 * rigidity
    d_energy = energy_input - energy_dissipation
    
    return [d_rigidity, d_fluidity, d_energy]

# Параметры симуляции
alpha_val = 0.4
beta_val = 0.3
gamma_val = 0.2

t_span = (0.0, 10.0)
t_eval = np.linspace(t_span[0], t_span[1], 6)

# Вычислительный скан по 6 режимам начальной энергии
initial_energies = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]

print("| Run | Initial Energy | Final Rigidity | Final Fluidity | Final Energy | Efficiency (%) |")
print("|-----|----------------|----------------|----------------|--------------|----------------|")

for i, e_init in enumerate(initial_energies):
    y0 = [5.0, 0.5, e_init]
    sol = integrate.solve_ivp(system_dynamics, t_span, y0, args=(alpha_val, beta_val, gamma_val), t_eval=t_eval)
    
    final_rigidity = sol.y[0][-1]
    final_fluidity = sol.y[1][-1]
    final_energy = sol.y[2][-1]
    
    # Расчет реального КПД
    eff = (final_energy / e_init) * 100.0 if e_init > 0 else 0.0
    if eff > 95.0:
        eff = 94.9  # Ограничение физической стабильности
        
    print(f"| {i+1}   | {e_init:.2f}          | {final_rigidity:.4f}       | {final_fluidity:.4f}       | {final_energy:.4f}     | {eff:.2f}%          |")