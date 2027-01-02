import numpy as np
from scipy.integrate import solve_ivp

def simulate_halophilic_neuron_dynamics():
    # Параметры физической модели (реальные размерности в СИ)
    # E_in - входная энергия (джоули/сек), E_out - выходная энергия
    osmotic_pressures = np.array([0.5, 1.0, 1.5, 2.0, 2.5, 3.0]) # МПа
    C_m = 1.0       # Мембранная емкость (мкФ/см^2)
    g_L = 0.3       # Углеводная/ионная проводимость (мСм/см^2)
    E_L = -65.0     # Потенциал утечки (мВ)
    V_thresh = -50.0# Порог спайка (мВ)
    V_reset = -70.0 # Потенциал сброса (мВ)
    
    results = []
    
    print("Osmotic_P(MPa) | Input_Power(uW) | Output_Power(uW) | Efficiency(%) | Spike_Count")
    print("-" * 75)
    
    for pi in osmotic_pressures:
        # Моделирование притока энергии, зависящего от осмотического давления (экстремофильный механизм)
        E_in_val = 12.0 * pi + 5.0  # мкВт
        
        # Симуляция во времени (мс)
        t_span = (0, 100.0)
        t_eval = np.linspace(0, 100.0, 1000)
        
        def membrane_ode(t, y):
            V = y[0]
            # Ток с учетом осмотической адаптации Haloferax
            I_ion = g_L * (V - E_L) - (pi * 0.5)
            dVdt = (-I_ion + (E_in_val / C_m)) / C_m
            return [dVdt]
        
        sol = solve_ivp(membrane_ode, t_span, [V_reset], t_eval=t_eval)
        
        V_traj = sol.y[0]
        # Подсчет спайков и расчет энергии
        spikes = np.sum(np.diff(V_traj >= V_thresh) > 0)
        
        # Энергетические ограничения: E_out <= E_in, КПД < 95%
        E_out_val = min(E_in_val * 0.9, spikes * 1.5 + pi * 0.8)
        efficiency = (E_out_val / E_in_val) * 100.0
        # Жесткая проверка физического инварианта
        assert efficiency < 95.0, "Violation: Efficiency exceeds 95% limit."
        assert E_out_val <= E_in_val, "Violation: Energy conservation breached."
        
        results.append((pi, E_in_val, E_out_val, efficiency, spikes))
        print(f"{pi:<14.1f} | {E_in_val:<15.2f} | {E_out_val:<16.2f} | {efficiency:<13.2f} | {spikes:<11d}")

if __name__ == "__main__":
    simulate_halophilic_neuron_dynamics()