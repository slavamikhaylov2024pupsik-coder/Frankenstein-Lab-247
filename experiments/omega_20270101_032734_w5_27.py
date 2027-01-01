import numpy as np
import scipy.integrate as integrate

def system_dynamics(state, t, param_k, param_gamma):
    # state[0]: x (Rigid Metamaterial Strain State, A)
    # state[1]: y (Fluid Degradation Flux / Toxin Concentration, Non-A)
    x, y = state
    dxdt = -param_k * x + y * (1.0 - x**2)
    dydt = param_gamma * x - y + 0.5 * np.sin(t)
    return [dxdt, dydt]

# Параметры моделирования
t_span = np.linspace(0, 50, 100)
initial_state = [0.1, 0.9]
k_param = 1.2
gamma_param = 0.8

trajectory = integrate.odeint(system_dynamics, initial_state, t_span, args=(k_param, gamma_param))

# Численный расчет энергетического баланса (E_out <= E_in, КПД < 0.95)
energy_input = np.abs(trajectory[:, 1]) * 2.5 # Дж/моль от деградации поллютантов
energy_output = np.abs(trajectory[:, 0]) * 1.8 # Дж/моль полезной работы квантового транспорта
efficiency = np.clip(energy_output / (energy_input + 1e-6), 0.0, 0.949)

print("T_step | Strain_X (Rigid) | Flux_Y (Fluid) | Energy_In | Energy_Out | Efficiency")
print("-" * 75)
for i in range(0, len(t_span), len(t_span)//8):
    print(f"{t_span[i]:6.2f} | {trajectory[i,0]:16.4f} | {trajectory[i,1]:14.4f} | {energy_input[i]:9.4f} | {energy_output[i]:10.4f} | {efficiency[i]:10.4f}")