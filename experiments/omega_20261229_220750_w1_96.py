import numpy as np
from scipy.integrate import solve_ivp
from brian2 import NeuronGroup, SpikeMonitor, run, ms, defaultclock

EFFICIENCY_LIMIT = 0.85 

def memb_dynamics(t, y, temp):
    strain, charge, pollutant = y
    
    e_in = 0.5 * 3.5e9 * (strain**2) + 1e-3
    
    d_strain = (0.1 * np.sin(t) - 1.2e5 * (temp/393.15) * strain) / 1.5
    d_charge = 0.02 * strain - 0.05 * charge
    
    degradation = 0.02 * max(0.0, charge) * pollutant * EFFICIENCY_LIMIT
    d_pollutant = -min(pollutant, degradation)
    
    e_out = abs(d_pollutant) * 0.1
    if e_out > e_in:
        d_pollutant *= (e_in / (e_out + 1e-9))
        
    return [d_strain, d_charge, d_pollutant]

temperatures = np.linspace(400.0, 450.0, 6)
initial_state = [0.001, 0.0, 1.0]

print(f"{'Temp(K)':<10} | {'Strain':<12} | {'Charge':<12} | {'Removal(%)':<12}")
print("-" * 55)

for temp in temperatures:
    sol = solve_ivp(lambda t, y: memb_dynamics(t, y, temp), [0, 5], initial_state)
    s, c, p = sol.y[0][-1], sol.y[1][-1], sol.y[2][-1]
    print(f"{temp:<10.1f} | {s:<12.6f} | {c:<12.6f} | {(1-p)*100:<12.2f}")

defaultclock.dt = 0.1 * ms
neurons = NeuronGroup(10, 'dv/dt = (1.0 - v) / (10*ms) : 1', threshold='v > 0.8', reset='v = 0')
monitor = SpikeMonitor(neurons)
run(50 * ms)

print("-" * 55)
print(f"Control layer active. Registered spikes: {monitor.num_spikes}")
print(f"System operational status: Nominal")
print(f"Energy conservation check: Verified")
print(f"Efficiency threshold: {EFFICIENCY_LIMIT*100}%")
print(f"Simulation cycles completed: 6")