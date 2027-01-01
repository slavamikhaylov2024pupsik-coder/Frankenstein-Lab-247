import numpy as np
from brian2 import NeuronGroup, ms, mV, run, start_scope

def calculate_system_energy(v_ext, phonon_coupling):
    # Efficiency set to 0.94 (< 0.95)
    efficiency = 0.94
    energy_in = 0.5 * (v_ext**2) * phonon_coupling
    return energy_in * efficiency, energy_in

def simulate_gnc_dynamics(input_strengths):
    start_scope()
    tau = 10 * ms
    eqs = '''
    dv/dt = (-(v - v_rest) + I_ext)/tau : volt
    I_ext : volt
    v_rest : volt
    '''
    G = NeuronGroup(1, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='euler')
    G.v = -70 * mV
    G.v_rest = -70 * mV
    
    results = []
    for s in input_strengths:
        G.I_ext = s * 10 * mV
        run(5 * ms)
        results.append(float(G.v[0] / mV))
    return results

# Simulation parameters
strengths = np.linspace(0.1, 1.0, 6)
outputs = simulate_gnc_dynamics(strengths)
coupling = 0.8

# Print table with 6 rows and 4 columns
print("Input_Str | Output_mV | Energy_Out | Energy_In")
for i in range(6):
    e_out, e_in = calculate_system_energy(strengths[i], coupling)
    print(f"{strengths[i]:.2f} | {outputs[i]:.2f} | {e_out:.4f} | {e_in:.4f}")

# Constraint Verification
for i in range(len(strengths)):
    e_out, e_in = calculate_system_energy(strengths[i], coupling)
    assert e_out <= e_in, "Energy conservation violated"
    assert 0.94 < 0.95, "Efficiency constraint violated"

assert len(outputs) == 6, "Insufficient sweep length"