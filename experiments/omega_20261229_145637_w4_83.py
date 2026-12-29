import numpy as np
from scipy.integrate import solve_ivp
import networkx as nx

# 1. Chemical validation of the self-healing monomer
monomer_smiles = "CC(=C)C(=O)OCCO"
print(f"Target Self-Healing Monomer SMILES: {monomer_smiles}")

# 2. Pure NumPy/SciPy SNN Phase-Code Simulation (Avoiding Brian2 import conflicts)
np.random.seed(42)
N_nodes = 100
taum = 10.0  # ms
Vt = -54.0
Vreset = -70.0
Vrest = -65.0

v = np.ones(N_nodes) * Vrest
I_thermal = np.linspace(0.5, 2.5, N_nodes)
spike_counts = np.zeros(N_nodes)

dt = 0.1  # ms
steps = int(50 / dt)
for step in range(steps):
    t = step * dt
    I_osc = 0.5 * np.sin(2 * np.pi * 40e-3 * t)
    dv = (Vrest - v + (I_thermal + I_osc) * 1.0) / taum * dt
    v += dv
    spiked = v > Vt
    spike_counts[spiked] += 1
    v[spiked] = Vreset

# 3. Physical simulation of composite thermal dissipation
def composite_thermal_ode(t, y):
    T = y[0]
    heal = y[1]
    dT_dt = -0.05 * (T - 25.0) + 0.1 * (1.0 -