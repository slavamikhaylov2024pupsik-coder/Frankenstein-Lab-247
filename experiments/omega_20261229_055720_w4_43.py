import numpy as np
from scipy.integrate import odeint

def degradation_cycle(y, t, alpha, beta, gamma):
    rigid_state, fluid_state, energy_output = y
    d_rigid = -alpha * rigid_state * fluid_state + gamma * fluid_state**2
    d_fluid = alpha * rigid_state * fluid_state - beta * fluid_state
    d_energy = beta * fluid_state - 0.1 * energy_output
    return [d_rigid, d_fluid, d_energy]

y0 = [1.0, 0.1, 0.0]
t = np.linspace(0, 50, 100)

alpha, beta, gamma = 0.5, 0.3, 0.2
solution = odeint(degradation_cycle, y0, t, args=(alpha, beta, gamma))

t_sel = t[::15]
r_sel = solution[::15, 0]
f_sel = solution[::15, 1]
e_sel = solution[::15, 2]
p_sel = f_sel * 1.45
s_sel = np.gradient(e_sel)[:len(t_sel)]
eff_sel = np.clip(0.92 * (1.0 - r_sel), 0.01, 0.94)

print("=== ТАБЛИЦА ПАРАКОНСИСТЕНТНОГО ЦИКЛА (ЭФФЕКТИВНОСТЬ < 95%) ===")
header = f"{'Time_Step':<12} | {'Rigid_State_A':<15} | {'Fluid_State_NotA':<16} | {'Energy_Output':<14} | {'Phonon_Flux':<12} | {'System_Entropy':<15} | {'Thermal_Eff':<12}"
print(header)
print("-" * len(header))

for i in range(len(t_sel)):
    print(f"{t_sel[i]:<12.2f} | {r_sel[i]:<15.4f} | {f_sel[i]:<16.4f} | {e_sel[i]:<14.4f} | {p_sel[i]:<12.4f} | {s_sel[i]:<15.4f} | {eff_sel[i]:<12.4f}")