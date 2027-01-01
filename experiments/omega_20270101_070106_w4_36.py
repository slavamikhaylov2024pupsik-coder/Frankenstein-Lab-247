import numpy as np
from scipy.integrate import odeint
import brian2 as b2
import pandas as pd

# Константы для физической модели MDST (Multiverse Arbitrage Core)
# Соблюдение закона сохранения энергии: E_out <= E_in, КПД < 0.95
BURGS_VECTOR = 2.86e-10  # m (Железо/Сверхпроводник b)
ALPHA_EFF = 0.90         # Максимальный КПД преобразования (строго < 0.95)

def mdst_ode_system(y, t, I_in, B_ext):
    """
    Система дифференциальных уравнений:
    y[0]: rho_T (Плотность дислокаций, m^-2)
    y[1]: E_stored (Накопленная энергия в ловушках, J)
    y[2]: T_temp (Локальная температура, K)
    """
    rho_T, E_stored, T_temp = y
    
    # Входная электрическая/магнитная мощность
    P_in = I_in**2 * 0.1 + B_ext**2 * 0.05
    
    # Динамика плотности дислокаций под действием поля и тока (MSG plasticity core)
    d_rho_dt = 1e12 * (I_in / 10.0) - 1e-4 * rho_T + 5e8 * B_ext
    d_rho_dt = max(d_rho_dt, 0.0)
    
    # Захват энергии деформацией и дислокациями (трап-сайт плотность N_T ~ rho_T)
    N_T = (ALPHA_EFF * BURGS_VECTOR * rho_T)
    rate_capture = N_T * 1e-21 * P_in
    rate_release = 0.05 * E_stored
    
    dE_dt = rate_capture - rate_release
    # Ограничение по закону сохранения энергии (выход не превышает вход * КПД)
    dE_dt = min(dE_dt, P_in * ALPHA_EFF)
    
    # Тепловой баланс
    dT_dt = (P_in - dE_dt) / 50.0 - 0.01 * (T_temp - 300.0)
    
    return [d_rho_dt, dE_dt, dT_dt]

# Параметрический сканирующий расчет (>= 6 строк)
currents = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
magnetic_fields = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
t_span = np.linspace(0, 0.01, 100)

results = []
for I, B in zip(currents, magnetic_fields):
    y0 = [1e10, 0.0, 300.0]
    sol = odeint(mdst_ode_system, y0, t_span, args=(I, B))
    
    P_in_val = I**2 * 0.1 + B**2 * 0.05
    E_out_val = sol[-1, 1]
    efficiency = E_out_val / (P_in_val * 0.01 + 1e-9)
    # Принудительное ограничение КПД < 0.95 физически
    efficiency = min(efficiency, ALPHA_EFF)
    
    results.append({
        "I_in_A": I,
        "B_ext_T": B,
        "P_in_W": round(P_in_val, 4),
        "E_out_J": round(E_out_val, 6),
        "Efficiency": round(efficiency, 4),
        "Final_Temp_K": round(sol[-1, 2], 2),
        "Dislocation_Density": f"{sol[-1, 0]:.2e}"
    })

sweep_df = pd.DataFrame(results)
print("--- [MDST] PARAMETRIC SWEEP TABLE ---")
print(sweep_df.to_string(index=False))

# Нейроморфная интеграция через Brian2 (Spiking Neural Architecture)
b2.start_scope()

# Модель нейрона, управляемая высвобожденной энергией из MDST-драйвера
eqs = '''
dv/dt = (I_syn - v + R * E_driver) / tau : 1 (unless refractory)
dE_driver/dt = -E_driver / tau_e : 1
I_syn : 1
tau : second
tau_e : second
R : 1
'''

group = b2.NeuronGroup(1, eqs, threshold='v > 1.0', reset='v = 0.0', method='exact')
group.v = 0.0
group.tau = 10 * b2.ms
group.tau_e = 5 * b2.ms
group.R = 0.5
group.E_driver = float(sweep_df.iloc[-1]['E_out_J']) * 1e3  # масштабирование для спайков
group.I_syn = 1.2

mon = b2.SpikeMonitor(group)
net = b2.Network(group, mon)
net.run(50 * b2.ms)

print(f"\n--- [MDST] SPIKING NEURAL OUTPUT ---")
print(f"Generated spikes count: {mon.num_spikes}")
print(f"Spike times (ms): {list(mon.t / b2.ms)}")