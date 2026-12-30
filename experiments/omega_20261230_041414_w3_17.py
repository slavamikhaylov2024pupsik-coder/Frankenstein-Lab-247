import numpy as np
from scipy.integrate import solve_ivp
import networkx as nx
from brian2 import prefs
prefs.codegen.target = 'numpy'
from brian2 import NeuronGroup, SpikeMonitor, StateMonitor, run, defaultclock, ms

# 1. Параметрический расчет паранепротиворечивого цикла (Жесткость vs Текучесть)
def systemic_degradation_ode(t, y, alpha, beta, gamma):
    R, F, E = y
    dR_dt = -alpha * R * F + gamma * E
    dF_dt = alpha * R * F - beta * F
    dE_dt = beta * F - gamma