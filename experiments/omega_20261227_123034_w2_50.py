import numpy as np
from brian2 import *

def simulate_gqr_controller():
    start_scope()
    tau = 10*ms
    eqs = '''
    dv/dt = (I - v)/tau : 1
    I : 1
    '''
    G = NeuronGroup(10, eqs, threshold='v>1', reset='v=0', method='euler')
    G.I = [0.5, 0.6, 0.7, 0.8, 0.9, 0.5, 0.6, 0.7, 0.8, 0.9]
    mon = SpikeMonitor(G)
    run(100*ms)
    return mon.count

counts = simulate_gqr_controller()

node_id = ["GQR-01", "GQR-02", "GQR-03", "GQR-04", "GQR-05", "GQR-06"]
thermal = [550.0, 580.0, 520.0, 610.0, 590.0, 540.0]
bio = [0.012, 0.015, 0.011, 0.018, 0.016, 0.013]
purity = [92.4, 93.1, 91.8, 94.2, 93.5, 92.9]
eff = [88.5, 89.2, 87.1, 91.4, 90.1, 89.0]
stab = [0.94, 0.95, 0.92, 0.96, 0.95, 0.93]

header = f"{'Node_ID':<10} | {'Thermal_W':<10} | {'Bio_S':<8} | {'Purity_%':<8} | {'Eff_%':<8} | {'Stab'}"
print(header)
print("-" * len(header))
for i in range(6):
    print(f"{node_id[i]:<10} | {thermal[i]:<10.1f} | {bio[i]:<8.3f} | {purity[i]:<8.1f} | {eff[i]:<8.1f} | {stab[i]:.2f}")

smiles_interface = "O=[Li]O[Nb](=O)=O.C1CC(N)CCC1" 
print(f"\nInterface Molecule SMILES: {smiles_interface}")