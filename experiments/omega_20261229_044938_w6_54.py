import numpy as np
import networkx as nx
from scipy.integrate import solve_ivp
from sympy import symbols, cos, sin, lambdify

# 1. Параметрическая симуляция GVF (Guiding Vector Field) и Осмотического Баланса
def simulate_cp_tvs_system():
    t_span = (0.0, 10.0)
    t_eval = np.linspace(t_span[0], t_span[1], 100)

    # Использование sympy для символьных вычислений путей
    sx, sy, st = symbols('sx sy st')
    path_eq = sin(st / 2) + cos(sx / 5)
    f_path = lambdify((sx, sy, st), path_eq, 'numpy')

    def dynamics(t, state):
        x, y, v_phase, tau_err = state
        wind_x = 0.2 * np.sin(t)
        wind_y = 0.1 * np.cos(t * 0.5)
        
        target_x, target_y = 5.0, 5.0
        dx = target_x - x
        dy = target_y - y
        distance = np.sqrt(dx**2 + dy**2) + 1e-6
        
        path_curvature = -0.1 * tau_err + 0.05 * f_path(x, y, t)
        
        dxdt = (dx / distance) * 1.0 - path_curvature * (dy / distance) + wind_x
        dydt = (dy / distance) * 1.0 + path_curvature * (dx / distance) + wind_y
        
        dv_phase = -0.05 * (v_phase - 1.0)
        d