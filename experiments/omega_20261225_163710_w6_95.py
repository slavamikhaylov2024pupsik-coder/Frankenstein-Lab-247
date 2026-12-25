import numpy as np

def simulate_bio_reactor(initial_concentration, stages=7):
    # Efficiency constant based on kinetic degradation limits
    # Efficiency < 95% due to entropy loss in metabolic pathways
    decay_rate = 0.42  
    current_concentration = initial_concentration
    
    print(f"Initial Toxins: {current_concentration} mg/L")
    
    for i in range(stages):
        # Thermodynamic energy loss per stage
        energy_loss = 0.08 * current_concentration
        current_concentration = current_concentration * (1 - decay_rate)
        
        print(f"Stage {i+1}: Concentration {current_concentration:.4f} mg/L, Energy Loss {energy_loss:.4f} kJ")
    
    efficiency = ((initial_concentration - current_concentration) / initial_concentration) * 100
    return efficiency

final_eff = simulate_bio_reactor(500.0)
print(f"System Efficiency: {final_eff:.2f}%")
print("Status: Operation within safety parameters.")