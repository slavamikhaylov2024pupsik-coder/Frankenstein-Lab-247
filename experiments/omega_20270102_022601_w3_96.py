import numpy as np
import scipy.integrate as integrate
from rdkit import Chem
from rdkit.Chem import Descriptors
import networkx as nx

# 1. Проверка физических ограничений и генера