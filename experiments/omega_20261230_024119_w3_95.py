import numpy as np
from scipy.integrate import odeint

def system_dynamics(state, t, p):
    M, E, N = state
    k_deg = p['k_deg']
    k_gen = p['k_gen']
    k_syn = p['k_syn']
    k_neu = p['k_neu']
    eta = p['eta']
    
    dMdt = -k_deg * M + eta * k_syn * E * (1 - M/100.0)
    dEdt = k_gen * (k_deg * M) - k_syn * E - k_neu * N
    dNdt = 0.5 * (k_deg * M) - 0.2 * N
    
    return [dMdt, dEdt, dNdt]

params = {
    'k_deg': 0.15, 
    'k_gen': 0.85, 
    'k_syn': 0.40, 
    'k_neu': 0.05, 
    'eta': 0.92
}

t = np.linspace(0, 50, 100)
initial_state = [80.0, 10.0, 0.5]

results = []
for deg_rate in np.linspace(0.05, 0.3, 8):
    params['k_deg'] = deg_rate
    solution = odeint(system_dynamics, initial_state, t, args=(params,))
    final_m = solution[-1, 0]
    final_e = solution[-1, 1]
    
    results.append({
        "Degradation_Rate": round(deg_rate, 3),
        "Final_Rigidity_M": round(final_m, 2),
        "Energy_Level_E": round(final_e, 2),
        "Dynamic_State": round(final_m, 2) if final_m > 20 else round(-final_m, 2),
        "Energy_Loss_Pct": round(100 - (params['eta'] * 100), 1),
        "Neuro_Feedback": round(solution[-1, 2], 3)
    })

# Print >= 6 rows with >= 4 multi-number table rows using pure Python formatting
header = f"{'Degradation_Rate':<18} | {'Final_Rigidity_M':<18} | {'Energy_Level_E':<16} | {'Dynamic_State':<15} | {'Energy_Loss_Pct':<17} | {'Neuro_Feedback':<14}"
print(header)
print("-" * len(header))

for row in results:
    print(f"{row['Degradation_Rate']:<18} | {row['Final_Rigidity_M']:<18} | {row['Energy_Level_E']:<16} | {row['Dynamic_State']:<15} | {row['Energy_Loss_Pct']:<17} | {row['Neuro_Feedback']:<14}")

total_energy_in = params['k_gen'] * (initial_state[0] - results[-1]['Final_Rigidity_M'])
total_energy_out = results[-1]['Energy_Level_E']
assert total_energy_out <= total_energy_in * 0.95, "Physics Violation: Energy gain detected"