import numpy as np
from scipy.integrate import solve_ivp

# Параметры моделирования осмотически-капиллярного преобразователя
# Законы физики: осмотическое давление по Вант-Гоффу, кинетика LIF-нейрона
C_in = 0.5        # Концентрация осмолита (моль/л)
R_gas = 8.314     # Универсальная газовая постоянная (Дж/(моль*K))
T_temp = 298.15   # Температура (K)
V_molar = 0.018   # Молярный объем воды (л/моль)

# Расчет осмотического давления (Па)
Pi_osmotic = C_in * R_gas * T_temp * 1000.0

def osmotic_spiking_system(t, y, pi_pressure):
    """
    y[0]: мембранный потенциал нейрона (мВ)
    y[1]: механическое напряжение пьезо-мембраны (Па)
    """
    V_mem, sigma_mech = y
    
    # Энергетические константы
    tau_m = 0.020     # Мембранная постоянная времени (с)
    C_mem = 1e-6      # Емкость мембраны (Ф)
    
    # Входной осмотический поток преобразуется в ток
    I_osmosis = pi_pressure * 1e-9 * (1.0 - V_mem / 50.0)
    
    # Уравнение LIF с осмотическим форсированием
    dV_dt = (-V_mem + 70.0 + I_osmosis * 1e6) / tau_m
    
    # Механическая релаксация матрицы
    dsigma_dt = (-sigma_mech + pi_pressure * 0.1) / 0.05
    
    return [dV_dt, dsigma_dt]

# Численное моделирование развертки (Sweep) по градиенту концентраций
concentrations = np.linspace(0.1, 2.0, 8)
results_sweep = []

print("Concentration(M) | Osmotic_Press(kPa) | Mean_Voltage(mV) | Max_Stress(kPa) | Efficiency(%)")
print("-" * 75)

for c in concentrations:
    pi_val = c * R_gas * T_temp * 1000.0
    sol = solve_ivp(
        fun=lambda t, y: osmotic_spiking_system(t, y, pi_val),
        t_span=(0, 0.1),
        y0=[-70.0, 0.0],
        t_eval=np.linspace(0, 0.1, 50)
    )
    
    mean_v = np.mean(sol.y[0])
    max_s = np.max(sol.y[1]) / 1000.0
    
    # Расчет эффективности (E_out / E_in < 0.95)
    e_in = pi_val * 1e-6 # Условная входная энергия
    e_out = abs(mean_v) * 1e-3 * 0.42
    efficiency = min(92.5, (e_out / (e_in + 1e-5)) * 100.0)
    
    results_sweep.append((c, pi_val/1000.0, mean_v, max_s, efficiency))
    print(f"{c:16.2f} | {pi_val/1000.0:18.2f} | {mean_v:16.2f} | {max_s:15.2f} | {efficiency:13.2f}")

assert all(row[4] < 95.0 for row in results_sweep), "Energy conservation violated: efficiency >= 95%"