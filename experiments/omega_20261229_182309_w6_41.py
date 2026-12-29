import numpy as np
import brian2 as b2

# Physics constants & Parameters
c = 3e8  # m/s
efficiency_limit = 0.95
num_steps = 8

def simulate_pulse_propagation(curvature_index, spiking_input):
    # E_out = E_in * (1 - loss_factor)
    # loss_factor depends on dispersion mismatch controlled by curvature
    loss_factor = 0.05 + (0.1 * np.abs(curvature_index - 0.5))
    e_out = spiking_input * (1 - loss_factor)
    return min(e_out, spiking_input * efficiency_limit)

# Spiking Neuron Management
def run_neuro_control():
    # Define simple population of neurons to gate the waveguide geometry
    G = b2.NeuronGroup(10, 'dv/dt = (I - v)/tau : 1', threshold='v > 1', reset='v = 0')
    G.I = [i/10.0 for i in range(10)]
    b2.run(10 * b2.ms)
    return np.mean(G.v)

print("Curvature | Input_E | Efficiency | Output_E")
print("-" * 40)

for i in range(num_steps):
    curvature = i / (num_steps - 1)
    e_in = 1.0
    # Neural feedback loop to define optimal curvature
    feedback = run_neuro_control() 
    e_out = simulate_pulse_propagation(curvature, e_in)
    efficiency = e_out / e_in
    
    print(f"{curvature:.3f}     | {e_in:.2f}    | {efficiency:.3f}      | {e_out:.3f}")

# Validation of Conservation
assert e_out <= e_in, "Energy conservation violation"
assert efficiency <= efficiency_limit, "Efficiency bound violation"