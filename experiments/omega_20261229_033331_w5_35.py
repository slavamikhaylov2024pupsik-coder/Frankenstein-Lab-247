import numpy as np
import scipy.integrate as integrate
import networkx as nx

time_steps = 1000
dt_sim = 0.001

t = np.linspace(0, time_steps * dt_sim, time_steps)
force = np.sin(2 * np.pi * 5 * t) * np.exp(-t)
displacement = integrate.cumulative_trapezoid(force, t, initial=0)