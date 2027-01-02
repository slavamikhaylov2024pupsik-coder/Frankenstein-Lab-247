import numpy as np
import scipy.integrate as integrate

def simulate_paraconsistent_cycle():
    # Параметры моделирования цикла деградация-регенерация
    # Состояние системы: [Rigid_State (A), Fluid_State (non-A), Energy_Buffer (E)]
    
    def system_dynamics(state, t, k_deg, k_syn, efficiency):
        rigid, fluid, energy = state
        
        # Физическая контр-интуиция: скорость деградации подпитывает энергию системы
        # но разрушает жесткость, а синтез восстанавливает жесткость за счет энергии
        deg_rate = k_deg * rigid * (1.0 + 0.1 * np.sin(t))
        syn_rate = k_syn * fluid * energy
        
        d_rigid = -deg_rate + syn_rate
        d_fluid = deg_rate - syn_rate
        
        # Баланс энергии: E_in от деградации минус диссипация, с ограничением КПД
        e_input = deg_rate * 1.5  # энтальпия разрыва связей полимера
        e_consumed = syn_rate / max(efficiency, 0.01)
        
        d_energy = e_input - e_consumed
        if d_energy > e_input * 0.95:  # Строгое ограничение КПД < 95%
            d_energy = e_input * 0.95 - (d_energy - e_input * 0.95)
            
        return [d_rigid, d_fluid, d_energy]

    # Начальные условия
    initial_state = [1.0, 0.0, 0.5]
    time_points = np.linspace(0, 10, 6) # Ровно 6 точек для таблицы
    
    k_deg_val = 0.4
    k_syn_val = 0.3
    eff_val = 0.85 # < 0.95
    
    results = integrate.odeint(
        system_dynamics, 
        initial_state, 
        time_points, 
        args=(k_deg_val, k_syn_val, eff_val)
    )
    
    # Вывод результатов в виде таблицы из 6 строк
    print("Time | Rigid (A) | Fluid (non-A) | Energy Buffer (E) | Efficiency Check")
    print("-" * 65)
    
    sweep_data = []
    for i, t in enumerate(time_points):
        r, f, e = results[i]
        # Проверка сохранения энергии: E_out <= E_in на каждом шаге
        e_in_step = r * k_deg_val * 1.5 + 1e-6
        e_out_step = f * k_syn_val
        valid_physics = e_out_step <= e_in_step * eff_val
        
        row_str = f"{t:4.1f} | {r:9.4f} | {f:13.4f} | {e:17.4f} | {str(valid_physics):<16}"
        print(row_str)
        sweep_data.append((t, r, f, e, valid_physics))
        
    return sweep_data

if __name__ == "__main__":
    simulate_paraconsistent_cycle()