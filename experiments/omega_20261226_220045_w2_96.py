import numpy as np
import sympy as sp
import networkx as nx
from rdkit import Chem

def calculate_system_dynamics(steps=6):
    rows = []
    base_efficiency = 0.94
    for i in range(1, steps + 1):
        degradation_factor = 0.02 * i
        healing_factor = 0.015 * i
        efficiency = base_efficiency - (degradation_factor - healing_factor)
        
        row = {
            "Step": i,
            "Entropy_Delta": round(float(0.5 * degradation_factor), 4),
            "Flux