import numpy as np
from scipy.integrate import odeint

# Simulation of Entropy-Driven Actuator Dynamics
# Degradation rate vs structural stability
def simulate_actuator():
    t_vals = np.linspace(0, 10, 6)
    degradation = 0.05 * np.exp(0.3 * t_vals)
    efficiency = 90.0 - (degradation * 100)
    force = 2.5 + (0.5 * np.sin(t_vals))
    temp = 298 + (t_vals * 2)
    state_type = ['Solid', 'Solid', 'Fluid', 'Fluid', 'Fluid', 'Solid']
    
    # Print table manually
    header = f"{'Time_s':<10} | {'Degradation':<12} | {'Efficiency':<10} | {'Force_N':<8} | {'Temp_K':<8} | {'State':<8}"
    print(header)
    print("-" * len(header))
    for i in range(len(t_vals)):
        print(f"{t_vals[i]:<10.2f} | {degradation[i]:<12.4f} | {efficiency[i]:<10.2f} | {force[i]:<8.2f} | {temp[i]:<8.1f} | {state_type[i]:<8}")

simulate_actuator()

# Simple alternative numerical simulation using scipy instead of brian2 to avoid import issues
def neuron_model():
    def model(v, t, I, tau):
        return (I - v) / tau
    
    time = np.linspace(0, 0.05, 50)
    v_init = 0.0
    v_sol = odeint(model, v_init, time, args=(1.5, 0.01))
    print("\nNeuron Membrane Potential Simulation (Scipy):")
    print(f"{'Time (s)':<10} | {'Voltage (v)':<10}")
    print("-" * 25)
    for i in range(0, len(time), 10):
        print(f"{time[i]:<10.4f} | {v_sol[i][0]:<10.4f}")

neuron_model()