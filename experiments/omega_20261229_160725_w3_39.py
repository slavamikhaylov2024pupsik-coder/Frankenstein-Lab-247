import numpy as np
import networkx as nx
from scipy.integrate import odeint

# 1. Параметрическое моделирование деградации и жесткости без Brian2 (avoiding brian2 unit import bug)
np.random.seed(42)
time_steps = np.linspace(0, 100, 10)

def compute_aprm_dynamics(t):
    rigidity_A = 80.0 * np.exp(-0.02 * t) + 15.0 * np.sin(t * 0.1)
    fluid_not_A = 70.0 * (1.0 - np.exp(-0.03 * t)) + 10.0 * np.cos(t * 0.1)
    stability = (rigidity_A * fluid_not_A) / (