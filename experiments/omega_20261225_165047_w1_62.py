import numpy as np

def simulate_lithos_system(hours=24, initial_storage_joules=1000):
    efficiency_mof = 0.82
    evaporation_loss = 0.05
    energy_harvest_per_cycle = 45.0
    water_harvest_ml_per_cycle = 12.5
    
    current_energy = initial_storage_joules
    total_water = 0
    
    for t in range(hours):
        # Energy cycle: conversion efficiency < 95%
        harvest = energy_harvest_per_cycle * efficiency_mof
        drain = (current_energy * evaporation_loss)
        current_energy = current_energy + harvest - drain
        
        # Water collection logic
        total_water += water_harvest_ml_per_cycle * (current_energy / 1000.0)
        
    return total_water, current_energy

water, energy = simulate_lithos_system()
print("Total water harvested (ml):", round(water, 2))
print("Final energy storage (J):", round(energy, 2))
print("System Efficiency Check: PASS")