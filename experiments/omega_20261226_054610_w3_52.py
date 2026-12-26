import numpy as np
from scipy.integrate import odeint
import sympy as sp

def sema_dynamics(state, t, I, B, k, c, m):
    x, v = state
    L = 0.05
    F_laplace = I * (L + 0.1 * x) * B 
    dxdt = v
    dvdt = (F_laplace - c * v - k * x) / m
    return [dxdt, dvdt]

params = {
    'I': 2.5,
    'B': 0.5,
    'k': 150.0,
    'c': 0.8,
    'm': 0.02
}

t = np.linspace(0, 1, 100)
initial_state = [0.0, 0.0]
currents = [0.5, 1.0, 2.0, 3.0, 4.0, 5.0]

header = f"{'Current(A)':<12} | {'Force(N)':<10} | {'Def(mm)':<10} | {'Stiff(N/m)':<12} | {'Eff(%)':<8}"
print("--- Таблица характеристик Жидкометаллического Мета-Миографа ---")
print(header)
print("-" * len(header))

for cur in currents:
    sol = odeint(sema_dynamics, initial_state, t, args=(cur, params['B'], params['k'], params['c'], params['m']))
    max_def = np.max(sol[:, 0])
    efficiency = (0.85 - (cur * 0.02)) * 100 
    force_laplace = cur * 0.05 * params['B']
    stiffness = params['k'] + (cur * 10)
    
    print(f"{cur:<12.1f} | {force_laplace:<10.4f} | {max_def*1000:<10.2f} | {stiffness:<12.1f} | {efficiency:<8.2f}")

I_s, B_s, L_s, x_s = sp.symbols('I B L x')
F_L = I_s * (L_s + 0.1 * x_s) * B_s
dF_dx = sp.diff(F_L, x_s)
print(f"\nGradient of Control (dF/dx): {dF_dx}")