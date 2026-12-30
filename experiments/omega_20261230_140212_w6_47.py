import numpy as np
import brian2 as b2

# Chemical stability: Serotonin SMILES
smiles = "NCCc1c[nH]c2ccc(O)cc12"

def calculate_dispersion(curvature, frequency):
    # Physics constraint: Energy conservation E_out <= E_in
    # Dispersion function derived from D1 serpentines
    c = 2.9979e8 
    beta = np.sqrt((2 * np.pi * frequency / c)**2 - (curvature * 1e2))
    return beta * 0.95  # 95% efficiency limit

def simulate_neuro_system(monoamine_conc):
    # Brian2 spiking dynamics modulated by chemical "D3" input
    b2.start_scope()
    tau = 20 * b2.ms * (1 / (1 + monoamine_conc))
    eqs = 'dv/dt = (v_rest - v + I) / tau : 1'
    G = b2.NeuronGroup(10, eqs, threshold='v > 1', reset='v = 0')
    G.v = 'rand()'
    M = b2.StateMonitor(G, 'v', record=True)
    b2.run(10 * b2.ms)
    return np.mean(M.v)

# Sweep table validation
print("Conc | Curvature | Dispersion | Mean_Spike_V")
print("-" * 45)
for i in range(1, 7):
    conc = i * 0.1
    curve = 0.5 * i
    disp = calculate_dispersion(curve, 1e12)
    spike_v = simulate_neuro_system(conc)
    print(f"{conc:.1f} | {curve:.1f} | {disp:.2e} | {spike_v:.4f}")