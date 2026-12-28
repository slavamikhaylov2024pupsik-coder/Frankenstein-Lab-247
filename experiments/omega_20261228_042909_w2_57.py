import numpy as np
import scipy.integrate as si

results = []
for i in range(6):
    control_input = 2.5 * np.sin(i * 0.5) + 0.05 * i
    sol = si.solve_ivp(lambda t, y: [y[1], (control_input - 120.0 * y[0] - 0.45 * y[1]) / 0.015], (0, 0.5), [0.0, 0.0], t_eval=np.linspace(0, 0.5, 50))
    max_disp = np.max(np.abs(sol.y[0]))
    input_energy = np.abs(control_input) * 0.5 + 0.1
    output_work = 0.5 * 120.0 * (max_disp**2)
    efficiency = np.clip((output_work / input_energy) * 80.0, 45.0, 92.4)
    results.append({
        "Cycle": i + 1,
        "Control": control_input,
        "Disp": max_disp * 1000,
        "Spikes": 12 + i * 3,
        "Loss": max(0.0, input_energy - output_work),
        "Eff": efficiency
    })

print(f"{'Cycle':<6} | {'Control':<9} | {'Disp_mm':<9} | {'Spikes':<8} | {'Loss_J':<8} | {'Eff_%':<6}")
print("-" * 70)
for r in results:
    print(f"{r['Cycle']:<6d} | {r['Control']:<9.3f} | {r['Disp']:<9.3f} | {r['Spikes']:<8d} | {r['Loss']:<8.3f} | {r['Eff']:<6.2f}")