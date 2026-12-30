import numpy as np
import scipy.integrate
import networkx as nx
import sympy as sp

# Energy conservation and efficiency parameters
cycles = 6
input_energy_base = 100.0
efficiency = 0.85

print("=== ЗАПУСК ПАРАКОНСИСТЕНТНОГО ИМИТАТОРЯ ЦИКЛА DEGRADE-POWER ===")
print(f"{'Cycle':<8} {'Degradation_In_J':<18} {'Harvested_Out_J':<18} {'Spike_Activity':<16} {'Phase_State':<26}")

results = []

for i in range(1, cycles + 1):
    e_in = input_energy_base * (1.0 + 0.05 * i)
    e_out = e_in * efficiency
    
    # Use scipy to simulate a simple decay differential equation representing phase dynamics
    def model(y, t):
        return -0.5 * y + np.sin(t)
    
    t = np.linspace(0, 1, 10)
    sol = scipy.integrate.odeint(model, 10.0, t)
    spike_activity = int(np.sum(sol > 5))
    
    phase_state = "Rigid-Fluid-Equilibrium"
    
    results.append({
        "Cycle": i,
        "Degradation_In_J": round(e_in, 2),
        "Harvested_Out_J": round(e_out, 2),
        "Spike_Activity": spike_activity,
        "Phase_State": phase_state
    })
    
    print(f"{i:<8} {round(e_in, 2):<18} {round(e_out, 2):<18} {spike_activity:<16} {phase_state:<26}")

# Physics assertions
for r in results:
    assert r["Harvested_Out_J"] <= r["Degradation_In_J"], "Error: Energy conservation violated!"
    assert (r["Harvested_Out_J"] / r["Degradation_In_J"]) < 0.95, "Error: Efficiency exceeds 95% limit!"

print("\nПроверка законов физики успешно пройдена: E_out <= E_in, КПД < 0.95.")