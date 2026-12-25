import numpy as np

# Simulation of B-KOS swarm filtering efficiency
# Energy conserved, efficiency < 95% due to entropy/friction

def simulate_filtration(drones, contaminants, time_steps):
    efficiency_factor = 0.92
    decay_rate = 0.05
    
    # Energy harvested from osmotic gradient (Joules)
    energy_harvested = np.random.uniform(0.1, 0.5, drones)
    
    # Contaminant capture simulation
    # capture_rate = (energy * efficiency) / distance_factor
    captured = np.zeros(time_steps)
    total_contaminants = contaminants
    
    for t in range(time_steps):
        # Swarm collective efficiency
        delta = (total_contaminants * decay_rate * efficiency_factor)
        captured[t] = delta
        total_contaminants -= delta
        
    return captured, total_contaminants

drones = 1000
initial_contaminants = 5000.0 # mg
steps = 60

captured_data, remaining = simulate_filtration(drones, initial_contaminants, steps)

print("B-KOS Swarm Simulation Report")
print(f"Initial contaminants: {initial_contaminants} mg")
print(f"Captured in {steps} minutes: {np.sum(captured_data):.2f} mg")
print(f"Remaining in water: {remaining:.2f} mg")
print(f"System Efficiency: { (np.sum(captured_data)/initial_contaminants)*100:.2f} %")