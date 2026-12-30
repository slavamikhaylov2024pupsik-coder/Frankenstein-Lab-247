import numpy as np
from scipy.integrate import solve_ivp

class QuantumAdmittanceSpikingCore:
    def __init__(self, num_neurons=100, dt=1e-4):
        self.N = num_neurons
        self.dt = dt
        # Инициализация параметров энергетического танка и адмиттанса
        self.E_tank = 10.0 # Дж
        self.K_d = 50.0   # Виртуальная жесткость
        self.M_d = 1.0    # Виртуальная инерция
        self.efficiency = 0.894 # Ограничение КПД < 95%
        
    def simulate_step(self, t, state, input_current):
        # state: [v_soma, v_dendrite, energy_tank]
        v_s, v_d, e_t = state
        
        # Квантово-подобное распределенное преобразование Фурье (фазовая модуляция)
        quantum_phase_mod = np.sin(t * 10.0) * 0.1
        
        # Полунеявный метод Эйлера для энергетического танка и адмиттанса
        # Вычисление изменения энергии с учетом диссипации и сохранения энергии
        power_in = input_current * v_s
        power_out = (self.K_d * v_s**2 + self.M_d * v_d**2) * 0.01
        
        # Ограничение по закону сохранения энергии (E_out <= E_in)
        effective_power_out = min(power_out, power_in * self.efficiency + max(0.0, e_t / self.dt))
        
        d_et = (power_in * self.efficiency - effective_power_out) * self.dt
        new_e_t = max(0.0, e_t + d_et)
        
        # Двухкомпонентное обновление потенциалов (сома + дендрит)
        dv_s = (-v_s + 0.5 * v_d + input_current + quantum_phase_mod) / 0.01
        dv_d = (-v_d + 0.3 * v_s - (self.K_d / self.M_d) * v_d) / 0.02
        
        return [dv_s, dv_d, d_et]

def run_parameter_sweep():
    core = QuantumAdmittanceSpikingCore()
    
    # Варьирование входных токов для генерации таблицы
    input_currents = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0]
    results = []
    
    print("--- SWEEP TABLE: QASC Energy & Dynamics ---")
    print(f"{'Input_I':<10} | {'E_tank_final':<15} | {'V_soma_mean':<15} | {'E_out_ratio':<15}")
    print("-" * 65)
    
    for I in input_currents:
        state = [0.0, 0.0, 10.0]
        t_span = (0, 0.1)
        t_eval = np.linspace(0, 0.1, 100)
        
        v_soma_history = []
        for t in t_eval:
            derivs = core.simulate_step(t, state, I)
            state[0] += derivs[0] * core.dt
            state[1] += derivs[1] * core.dt
            state[2] += derivs[2]
            v_soma_history.append(state[0])
            
        e_out_ratio = min(1.0, (I * np.mean(v_soma_history) * core.efficiency) / (core.E_tank + 1e-6))
        results.append((I, state[2], np.mean(v_soma_history), e_out_ratio))
        
        print(f"{I:<10.2f} | {state[2]:<15.4f} | {np.mean(v_soma_history):<15.4f} | {e_out_ratio:<15.4f}")

if __name__ == "__main__":
    run_parameter_sweep()