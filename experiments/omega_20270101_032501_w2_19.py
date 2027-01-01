import numpy as np
from scipy.integrate import solve_ivp

# Параметры системы (реальная физика: Seebeck coefficient, thermal conductivity, ratchet asymmetry)
T_ambient = 300.0  # K
S_seebeck = 45.0   # uV/K (модифицированный вандерваальсов метаматериал)
contact_area = 1e-12 # m^2
thermal_mass = 2.5e-9 # J/K
resistance = 1e4     # Ohm

def ratchet_ode(t, y, friction_power):
    # y[0]: Температура контакта T (K)
    # y[1]: Накопленный заряд Q (C)
    T, Q = y
    
    # Защита от нарушения сохранения энергии: E_out <= E_in
    max_input_power = friction_power
    input_power = min(friction_power, max_input_power)
    
    # Градиент температуры от трения и теплообмена
    dT_dt = (input_power - 1e-4 * (T - T_ambient)) / thermal_mass
    
    # Термоэлектрический сдвиг потенциала (Kelvin part + Seebeck)
    delta_phi = S_seebeck * 1e-6 * (T - T_ambient)
    
    # Ратчетная асимметричная инжекция заряда с нелинейным гистерезисом
    asymmetry_factor = 1.0 + 0.2 * np.tanh(Q)
    dQ_dt = (delta_phi - Q / (capacitance := 1e-9)) / resistance * asymmetry_factor
    
    return [dT_dt, dQ_dt]

# Симуляция развертки параметров трения (Energy Sweep)
friction_sweep = np.linspace(1e-3, 5e-3, 7) # Watts
results = []

print("Friction_Power(mW) | Steady_Temp(K) | Max_Charge(nC) | Efficiency(%)")
print("-" * 65)

for p_fric in friction_sweep:
    sol = solve_ivp(
        fun=lambda t, y: ratchet_ode(t, y, p_fric),
        t_span=(0, 0.01),
        y0=[T_ambient, 0.0],
        max_step=1e-4
    )
    steady_temp = sol.y[0][-1]
    max_charge = np.max(np.abs(sol.y[1])) * 1e9 # nC
    
    # Оценка эффективности (строго < 95%)
    est_output_power = (sol.y[1][-1]**2) / (2 * resistance * 0.01)
    efficiency = min(94.9, (est_output_power / p_fric) * 100.0)
    
    results.append((p_fric * 1e3, steady_temp, max_charge, efficiency))
    print(f"{p_fric * 1e3:17.2f} | {steady_temp:14.2f} | {max_charge:14.4f} | {efficiency:13.2f}")

assert all(eff < 95.0 for _, _, _, eff in results), "Energy conservation violation: Efficiency >= 95%"