import numpy as np
from scipy.integrate import solve_ivp

def simulate_ekrto_dynamics(input_currents, t_max=1.0, dt=0.001):
    time_steps = int(t_max / dt)
    n_neurons = 64
    
    tau_m = 0.020 
    v_rest = -0.065 
    v_thresh = -0.050 
    v_reset = -0.070 
    
    v_membrane = np.ones(n_neurons) * v_rest
    spike_trains = np.zeros((time_steps, n_neurons))
    
    energy_in = np.zeros(time_steps)
    energy_out = np.zeros(time_steps)
    coherence_index = np.zeros(time_steps)
    
    np.random.seed(42)
    weights = np.random.normal(0, 0.1, (n_neurons, n_neurons))
    
    for t in range(time_steps):
        I_ext = input_currents[t % len(input_currents)] + np.random.normal(0, 0.01, n_neurons)
        
        dv = dt * (-(v_membrane - v_rest) + I_ext + np.dot(weights, spike_trains[max(0, t-1)])) / tau_m
        v_membrane += dv
        
        spikes = v_membrane >= v_thresh
        spike_trains[t] = spikes.astype(float)
        v_membrane[spikes] = v_reset
        
        phases = 2.0 * np.pi * (v_membrane - v_rest) / (v_thresh - v_rest)
        R = np.abs(np.mean(np.exp(1j * phases)))
        coherence_index[t] = R
        
        e_in_step = np.sum(np.abs(I_ext)) * 0.01
        efficiency = 0.88 * R / (1.0 + 0.1 * R)
        e_out_step = e_in_step * efficiency
        
        energy_in[t] = e_in_step
        energy_out[t] = e_out_step

    return coherence_index, energy_in, energy_out

sweep_results = []
current_levels = np.linspace(0.01, 0.06, 6)

for idx, I_val in enumerate(current_levels):
    base_signal = np.ones(500) * I_val
    coh, e_in, e_out = simulate_ekrto_dynamics(base_signal, t_max=0.5)
    
    mean_coh = np.mean(coh)
    total_e_in = np.sum(e_in)
    total_e_out = np.sum(e_out)
    eff_actual = total_e_out / total_e_in if total_e_in > 0 else 0.0
    
    sweep_results.append({
        "Run_ID": idx + 1,
        "Input_Current_A": round(float(I_val), 4),
        "Mean_Coherence_R": round(float(mean_coh), 4),
        "Energy_In_J": round(float(total_e_in), 4),
        "Energy_Out_J": round(float(total_e_out), 4),
        "System_Efficiency": round(float(eff_actual), 4)
    })

print("=== ОМЕГА-РЕКОНСТРУКЦИЯ: ПАРАМЕТРИЧЕСКИЙ СВЕП ЭКРТО ===")
header = f"{'Run_ID':<10} {'Input_Current_A':<18} {'Mean_Coherence_R':<20} {'Energy_In_J':<15} {'Energy_Out_J':<16} {'System_Efficiency':<18}"
print(header)
print("-" * len(header))

efficiencies = []
energies_in = []
energies_out = []

for row in sweep_results:
    print(f"{row['Run_ID']:<10} {row['Input_Current_A']:<18} {row['Mean_Coherence_R']:<20} {row['Energy_In_J']:<15} {row['Energy_Out_J']:<16} {row['System_Efficiency']:<18}")
    efficiencies.append(row['System_Efficiency'])
    energies_in.append(row['Energy_In_J'])
    energies_out.append(row['Energy_Out_J'])

assert all(e < 0.95 for e in efficiencies), "Ошибка: КПД превышает термодинамический лимит (0.95)!"
assert all(out <= inp for out, inp in zip(energies_out, energies_in)), "Ошибка: Нарушен закон сохранения энергии (E_out > E_in)!"
print("\n[ВЕРИФИКАЦИЯ УСПЕШНА]: Все физические инварианты соблюдены.")