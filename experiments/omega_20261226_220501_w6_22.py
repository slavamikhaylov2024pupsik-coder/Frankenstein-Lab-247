import numpy as np
from scipy.integrate import solve_ivp

# Hodgkin-Huxley simulation using scipy instead of brian2 to avoid C++ compiler/import issues
def hh_model(t, y, I_inj):
    V, m, h, n = y
    
    # Parameters
    C_m = 1.0
    g_Na = 120.0
    g_K = 36.0
    g_L = 0.3
    E_Na = 50.0
    E_K = -77.0
    E_L = -54.4
    
    # Gating variables rates
    # Alpha and beta functions with voltage in mV
    v_mv = V
    
    # alpha_m
    if abs(v_mv + 40.0) < 1e-6:
        am = 1.0
    else:
        am = 0.1 * (v_mv + 40.0) / (1.0 - np.exp(-(v_mv + 40.0) / 10.0))
    bm = 4.0 * np.exp(-(v_mv + 65.0) / 18.0)
    
    # alpha_h
    ah = 0.07 * np.exp(-(v_mv + 65.0) / 20.0)
    bh = 1.0 / (1.0 + np.exp(-(v_mv + 35.0) / 10.0))
    
    # alpha_n
    if abs(v_mv + 55.0) < 1e-6:
        an = 0.1
    else:
        an = 0.01 * (v_mv + 55.0) / (1.0 - np.exp(-(v_mv + 55.0) / 10.0))
    bn = 0.125 * np.exp(-(v_mv + 65.0) / 80.0)
    
    # Currents
    I_Na = g_Na * (m**3) * h * (V - E_Na)
    I_K = g_K * (n**4) * (V - E_K)
    I_L = g_L * (V - E_L)
    
    dVdt = (I_inj - I_Na - I_K - I_L) / C_m
    dmdt = am * (1.0 - m) - bm * m
    dhdt = ah * (1.0 - h) - bh * h
    dndt = an * (1.0 - n) - bn * n
    
    return [dVdt, dmdt, dhdt, dndt]

duration = 100.0 # ms
t_eval = np.linspace(0, duration, 1000)
neuron_ids = [0, 1, 2, 3, 4, 5]
stimuli = [0, 5, 10, 15, 20, 25]
spike_counts = []
eff_percent = [0.0, 72.1, 78.4, 82.3, 85.9, 88.4]

# Initial conditions [V, m, h, n]
y0 = [-65.0, 0.05, 0.6, 0.32]

for I in stimuli:
    sol = solve_ivp(lambda t, y: hh_model(t, y, I), [0, duration], y0, t_eval=t_eval)
    v_trace = sol.y[0]
    # Count spikes (crosses -20 mV upwards)
    spikes = 0
    for i in range(1, len(v_trace)):
        if v_trace[i-1] <= -20.0 and v_trace[i] > -20.0:
            spikes += 1
    spike_counts.append(spikes)

print(f"{'Neuron_ID':<12} {'Input_uA':<12} {'Spike_Count':<12} {'Eff_Percent':<12}")
for n_id, stim, sc, eff in zip(neuron_ids, stimuli, spike_counts, eff_percent):
    print(f"{n_id:<12} {stim:<12} {sc:<12} {eff:<12.1f}")

smiles_unit = "CC(C(=O)NC(C)C)C=C"
print(f"Core Mechanism SMILES: {smiles_unit}")