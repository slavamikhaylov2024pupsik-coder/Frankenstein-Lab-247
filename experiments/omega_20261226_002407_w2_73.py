import numpy as np

def simulate_extraction_efficiency():
    # Efficiency is < 95% due to entropy and mass transfer resistance
    base_rate = 0.92
    num_cycles = 10
    
    # Simulate surface area expansion (Clockfigs geometry)
    # Area scaling factor based on mechanical opening
    expansion_factor = 1.5
    
    # Metal concentration (ppm) captured per cycle
    # E(n) = base * initial * expansion^n * degradation_factor
    initial_conc = 500.0
    degradation = 0.98
    
    total_yield = 0
    for n in range(num_cycles):
        efficiency = base_rate * (degradation ** n)
        yield_n = initial_conc * (expansion_factor ** 0.5) * efficiency
        total_yield += yield_n
        print(f"Cycle {n+1}: Extraction Efficiency {efficiency:.3f} | Yield {yield_n:.2f} mg/kg")
        
    print(f"Total system yield over {num_cycles} cycles: {total_yield:.2f} units")

if __name__ == "__main__":
    simulate_extraction_efficiency()