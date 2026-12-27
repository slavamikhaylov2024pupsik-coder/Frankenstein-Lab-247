import numpy as np

def simulate_degradation_cycle(cycles=10):
    degradation_rate = 0.12
    recovery_efficiency = 0.68
    
    header = f"{'Cycle':<8} | {'Stress':<8} | {'Degradation':<12} | {'Energy(uJ)':<12} | {'Eff(%)':<8} | {'Phase'}"
    print(header)
    print("-" * len(header))
    
    for i in range(cycles):
        stress = np.random.uniform(0.5, 1.0)
        potential_energy = stress * degradation_rate
        actual_output = potential_energy * recovery_efficiency
        
        print(f"{i+1:<8} | {round(stress, 3):<8} | {degradation_rate:<12} | {round(actual_output * 100, 2):<12} | {round(recovery_efficiency * 100, 1):<8} | {'Rigid_Fluid_Hybrid'}")

simulate_degradation_cycle(6)

tau = 0.01
stress_input = 0.8
I_val = 0.4
v = 0.0
dt = 0.001
time_steps = int(0.05 / dt)

print("\nSNN Oscillation Control Simulation:")
print(f"{'Step':<8} | {'v':<8} | {'Spike'}")
print("-" * 25)

for step in range(time_steps):
    dv = (-(v - 0.2 * stress_input) + I_val) / tau * dt
    v += dv
    spike = False
    if v > 0.5:
        v = 0.0
        spike = True
    if step % 10 == 0:
        print(f"{step:<8} | {round(v, 4):<8} | {str(spike)}")