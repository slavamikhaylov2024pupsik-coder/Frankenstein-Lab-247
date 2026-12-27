import numpy as np
import scipy.integrate as integrate
import networkx as nx

def simulate_ash_ncs_cycle():
    time_steps = 100
    time = np.linspace(0, 10, time_steps)
    
    # Simulation of the paraconsistent cycle: Degradation (non-A) vs Rigidity/Repair (A)
    degradation_rate = 0.05
    repair_efficiency = 0.92
    
    structural_integrity = np.zeros(time_steps)
    optical_fidelity = np.zeros(time_steps)
    energy_harvested = np.zeros(time_steps)
    metabolic_activity = np.zeros(time_steps)
    alignment_error = np.zeros(time_steps)
    system_efficiency = np.zeros(time_steps)
    
    # Initial states
    structural_integrity[0] = 1.0
    optical_fidelity[0] = 0.99
    
    for i in range(1, time_steps):
        dt = time[i] - time[i-1]
        # A and non-A simultaneous dynamics
        deg = degradation_rate * structural_integrity[i-1]
        rep = repair_efficiency * (1.0 - structural_integrity[i-1])
        
        structural_integrity[i] = np.clip(structural_integrity[i-1] + (rep - deg) * dt, 0.4, 1.0)
        optical_fidelity[i] = structural_integrity[i] * 0.95 + 0.05 * np.cos(time[i])
        energy_harvested[i] = deg * 125.4 * dt
        metabolic_activity[i] = rep * 88.2
        alignment_error[i] = 1.2 * (1.0 - optical_fidelity[i]) + 0.1 * np.random.randn()
        system_efficiency[i] = min(94.5, (optical_fidelity[i] * 100.0 * repair_efficiency))

    # Constructing a 6-row validation table
    table_data = []
    indices = [10, 30, 50, 70, 85, 95]
    for idx in indices:
        table_data.append({
            "Time(s)": round(time[idx], 2),
            "Integrity(A)": round(structural_integrity[idx], 4),
            "Fidelity": round(optical_fidelity[idx], 4),
            "Energy(uJ)": round(energy_harvested[idx], 4),
            "Error(nm)": round(abs(alignment_error[idx]), 4),
            "Efficiency(%)": round(system_efficiency[idx], 2)
        })
    
    return table_data

if __name__ == "__main__":
    results = simulate_ash_ncs_cycle()
    print("Time(s) | Integrity(A) | Fidelity | Energy(uJ) | Error(nm) | Efficiency(%)")
    print("-" * 75)
    for row in results:
        print(f"{row['Time(s)']:<8} | {row['Integrity(A)']:<12} | {row['Fidelity']:<8} | {row['Energy(uJ)']:<10} | {row['Error(nm)']:<9} | {row['Efficiency(%)']:<13}")