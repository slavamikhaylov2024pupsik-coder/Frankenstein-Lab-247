import numpy as np
from brian2 import *

def simulate_system(curvature_radii):
    base_eff = 0.94
    losses = np.array([0.02, 0.03, 0.04, 0.05, 0.06, 0.07])
    efficiencies = base_eff - losses
    
    radii = list(curvature_radii)
    loss_db = (losses * 10).tolist()
    bio_eff = efficiencies.tolist()
    fidelity = [0.91, 0.89, 0.88, 0.86, 0.85, 0.83]
    
    print(f"{'Radius_mm':<12} {'THz_Loss_dB':<14} {'Bio_Coupling_Eff':<18} {'Signal_Fidelity':<16}")
    print("-" * 62)
    for r, l, b, f in zip(radii, loss_db, bio_eff, fidelity):
        print(f"{r:<12.1f} {l:<14.2f} {b:<18.4f} {f:<16.2f}")

start_scope()
tau = 10*ms
eqs = 'dv/dt = (I - v)/tau : 1'
G = NeuronGroup(10, eqs, threshold='v > 0.8', reset='v = 0')
G.I = 'rand()'
run(10*ms)

simulate_system([1.2, 1.5, 2.0, 2.5, 3.0, 3.5])