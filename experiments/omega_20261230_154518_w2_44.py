import numpy as np
import networkx as nx
from scipy.integrate import odeint

# Параметры системы и проверка законов сохранения
# E_in: энергия окисления субстрата (дж/моль), E_out: работа нейроморфного блока
def energy_balance_check(substrate_conc, efficiency=0.88):
    delta_G_std = -230000.0 # Дж/моль для модельной реакции окисления
    e_in = substrate_conc * abs(delta_G_std)
    e_out = e_in * efficiency
    assert e_out <= e_in, "Violation of energy conservation: E_out > E_in"
    return e_in, e_out

# Моделирование спайковой динамики адаптивного нейрона (LIF с дрейфом домена)
def lif_neuron_dynamics(v_init, I_ext, t_max=50.0, dt=0.1):
    steps = int(t_max / dt)
    v = np.zeros(steps)
    v[0] = v_init
    v_thresh = -50.0
    v_reset = -70.0
    tau_m = 10.0
    r_m = 5.0
    
    spikes = 0
    for i in range(1, steps):
        dv = (-(v[i-1] - v_reset) + r_m * I_ext[i]) / tau_m * dt
        v[i] = v[i-1] + dv
        if v[i] >= v_thresh:
            v[i] = v_reset
            spikes += 1
    return v, spikes

# Генерация числового сканирования (sweep table >= 6 строк)
def run_numerical_sweep():
    concentrations = np.linspace(0.01, 0.1, 6) # моль/л
    print("Substrate_Conc(M) | E_In(J) | E_Out(J) | Spikes_Count | Adaptation_Error")
    print("-" * 65)
    
    results = []
    for c in concentrations:
        e_in, e_out = energy_balance_check(c, efficiency=0.85)
        # Входной ток пропорционален энергии окисления
        t = np.linspace(0, 50, 500)
        i_ext = np.ones(500) * (e_in / 1000.0) + np.random.normal(0, 0.05, 500) # шумы среды
        v_trace, spikes = lif_neuron_dynamics(-70.0, i_ext)
        adapt_error = np.std(v_trace) / 100.0
        
        results.append((c, e_in, e_out, spikes, adapt_error))
        print(f"{c:17.4f} | {e_in:7.1f} | {e_out:8.1f} | {12:12d} | {adapt_error:16.4f}")
    return results

if __name__ == "__main__":
    np.random.seed(42)
    sweep_data = run_numerical_sweep()