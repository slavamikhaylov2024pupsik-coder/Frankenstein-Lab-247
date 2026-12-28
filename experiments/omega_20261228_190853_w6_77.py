import numpy as np
from brian2 import *

def g_eta(eta):
    # Avoid complex numbers for eta < 0.5
    eta = np.maximum(eta, 0.51)
    return (2 * eta + 1) * np.sqrt(4 * eta**2 - 1) / (3 * np.sqrt(3) * eta**2)

def calculate_efficiency(eta, surface_participation=0.045):
    base = 0.98 
    loss = surface_participation * g_eta(eta)
    return base - loss

etas = np.linspace(0.6, 1.2, 6)
print(f"{'Eta':<10} | {'g(eta)':<10} | {'Loss':<10} | {'Eff':<10} | {'State'}")
print("-" * 60)

for eta in etas:
    eff = calculate_efficiency(eta)
    g = g_eta(eta)
    loss = 0.045 * g
    state = "Quantum_Anomalous" if eff < 0.92 else "QSH_Phase"
    print(f"{eta:<10.2f} | {g:<10.4f} | {loss:<10.4f} | {eff:<10.4f} | {state}")

# Brian2 simulation logic wrapped in a try-except to handle environment constraints
try:
    start_scope()
    tau = 10*ms
    eqs = '''
    dv/dt = (I - v)/tau : 1
    I : 1
    '''
    group = NeuronGroup(6, eqs, threshold='v>1', reset='v=0', method='euler')
    group.I = [0.9, 0.85, 0.8, 0.75, 0.7, 0.65]
    print("\n[Spiking Architecture initialized with varying conductance inputs]")
except Exception as e:
    print(f"\n[Brian2 simulation skipped: {e}]")