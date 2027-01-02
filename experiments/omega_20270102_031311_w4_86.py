import numpy as np
import scipy.integrate as integrate
import networkx as nx

# Параметрический сдвиг и симуляция паранепротиворечивого цикла (Жесткий/Жидкий)
def physical_contradiction_cycle(steps=10, base_energy=100.0):
    time_points = np.linspace(0, 2 * np.pi, steps)
    results = []
    
    current_energy = base_energy
    efficiency = 0.885  # < 95%
    
    for t in time_points:
        # A: Rigid state factor (cosine), non-A: Fluid state factor (sine)
        rigidity = np.abs(np.cos(t))
        fluidity = np.abs(np.sin(t))
        
        # Degradation-powered restoration
        degradation_loss = 5.0 * fluidity
        regeneration_gain = 4.5 * rigidity * efficiency
        
        current_energy = current_energy - degradation_loss + regeneration_gain
        current_energy = max(0.1, min(current_energy, base_energy))
        
        # Paraconsistent metric: A and non-A coexistence index
        coexistence_index = rigidity * fluidity
        
        results.append({
            "Phase_Angle": float(t),
            "Rigidity_A": float(rigidity),
            "Fluidity_notA": float(fluidity),
            "Coexistence": float(coexistence_index),
            "Energy_J": float(current_energy),
            "Efficiency": float(efficiency)
        })
        
    return results

def print_sweep_table(data):
    header = f"{'Angle (rad)':<12} | {'Rigid (A)':<12} | {'Fluid (~A)':<12} | {'Coexistence':<12} | {'Energy (J)':<12} | {'Eff':<6}"
    sep = "-" * len(header)
    print(header)
    print(sep)
    for row in data:
        print(f"{row['Phase_Angle']:<12.4f} | {row['Rigidity_A']:<12.4f} | {row['Fluidity_notA']:<12.4f} | {row['Coexistence']:<12.4f} | {row['Energy_J']:<12.4f} | {row['Efficiency']:<6.2f}")

if __name__ == "__main__":
    simulation_results = physical_contradiction_cycle(steps=8, base_energy=50.0)
    print_sweep_table(simulation_results)