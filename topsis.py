"""
Cut & Fill Stope Geometry Optimizer
HYBRID: Single-Metal & Polymetallic | NSGA-II + TOPSIS + Monte Carlo

Author: Doğa Kasap
Institution: Hacettepe University Mining Engineering

"""
import numpy as np
from typing import Optional, Tuple 

class TOPSISSelector:
    """
    TOPSIS decision making for multi-objective optimization results.
    
    Uses Min-Max normalization to handle objective scale disparity,
    which is more robust than vector normalization for problems with
    widely varying objective magnitudes.
    
    """
    def __init__(self, weights: Optional[np.ndarray] = None): 
        """
        Starts TOPSIS Selector
        
        Parameters:
        
        weights: np.ndarray, optional
            Objective weights (must sum to 1.0). If None, uses equal weights.
            For 2 objectives: [w_npv, w_cost]
        """
        if weights is None:
            self.weights = np.array([0.5, 0.5])   
        else:
            weights = np.asarray(weights)  
            if not np.isclose(weights.sum(), 1.0):
                raise ValueError(f"Weights must sum to 1.0, got {weights.sum():.4f}")
            self.weights = weights

    def select(self, F: np.ndarray) -> Tuple[int, np.ndarray]:
        """
        Selects the best solution from Pareto front using TOPSIS
        
        Parameters:
        
        F: np.ndarray, shape(n_solutions, n_objectives)
            
            Objective values from optimization
            F[:, 0] = Negative NPV (to minimize, will be converted back)
            F[:, 1] = Unit Cost (to minimize)
            
        Returns:
            
            best_idx: int --> Index of best solution
            
            C: np.ndarray --> Closeness coefficients for all solutions (higher is better)
         
        Algorithm:
            1. Convert objectives to "benefit" type (higher is better)
            2. Normalize using Min-Max scaling (0-1)
            3. Apply weights
            4. Calculate distances to ideal and anti-ideal solutions
            5. Rank by relative closeness
        """
        #Safety Check
        if F.shape[0] < 2:
            raise ValueError("TOPSIS requires at least 2 solutions")
        
        if F.shape[1] != len(self.weights):
            raise ValueError(
                f"Number of objectives ({F.shape[1]}) must match"
                f"Number of weights ({len(self.weights)})"
            )
            
        #Orientation Step 
        real_npv = -F[:, 0] #NPV was negative for pymoo library minimization, so flipped it back to positive
        
        unit_cost = F[:, 1] #Unit Cost is positive to minimize
        
        #Normalization Step 
        npv_min, npv_max = np.min(real_npv), np.max(real_npv)
        
        if npv_max - npv_min < 1e-9:
            norm_npv = np.ones_like(real_npv)
        else:
            norm_npv = (real_npv - npv_min) / (npv_max - npv_min)
            
        cost_min, cost_max = np.min(unit_cost), np.max(unit_cost)
        if cost_max - cost_min < 1e-9:
            norm_cost = np.ones_like(unit_cost)
        else:
            norm_cost = (cost_max - unit_cost) / (cost_max - cost_min)
        
        #Weighting Step
        weighted_matrix = np.column_stack([
            norm_npv * self.weights[0],
            norm_cost * self.weights[1]
        ])
        
        #Ideal Negative and Positive Solution Calculation Step
        ideal_solution = np.max(weighted_matrix, axis=0) #Best Case
        
        negative_ideal = np.min(weighted_matrix, axis=0) #Worst Case
        
        #Distance to Ideal Points Step
        S_plus = np.sqrt(np.sum((weighted_matrix - ideal_solution)**2, axis=1))
        
        S_minus = np.sqrt(np.sum((weighted_matrix - negative_ideal)**2, axis=1))
        
        #Relative Closeness
        C = S_minus / (S_plus + S_minus + 1e-10)
        
        #Selection
        best_idx = np.argmax(C)
        
        return best_idx, C
    
    def get_rankings(self, F: np.ndarray) -> np.ndarray:
        """
        Get rankings for all solutions 1 = best, n = worst
        
        Parameters:
        
        F: np.ndarray
        Objective values
        
        Return:
        rankings: np.ndarray
        Rank of each solution
        """
        _, C = self.select(F)
        
        # Higher C is better, so rank in descending order
        rankings = np.argsort(-C) + 1  # +1 for 1-indexed ranking
        
        return rankings
    
def topsis_selection(F:np.ndarray, weights:Optional[np.ndarray] = None) -> Tuple[int, np.ndarray]:
    """
    Parameters:

    F : np.ndarray
    Objective matrix
    weights : np.ndarray, optional
    Objective weights

    Returns:

    best_idx : int
    Index of best solution
    C : np.ndarray
    Closeness coefficients
    """
    selector = TOPSISSelector(weights=weights)
    return selector.select(F)

if __name__ == "__main__":
    
    print("Test Case: Simple Pareto Front")
    F = np.array([
        [-10000, 50], #High NPV, High Cost
        [-7000, 40],  #Medium NPV, Medium Cost
        [-5000, 35],  #Lower NPV, Lower Cost
    ])
    
    selector = TOPSISSelector(weights=np.array([0.5,0.5]))
    best_idx, C = selector.select(F)
    
    print(f"Closeness scores: {C}")
    print(f"Best solution: {best_idx} (C={C[best_idx]:.4f})")
    print(f"Rankings: {selector.get_rankings(F)}")
    
    print("\nTest Case 2: Weight Sensitivity")
    for w_npv in [0.2, 0.5, 0.8]:
        selector = TOPSISSelector(weights=np.array([w_npv, 1-w_npv]))
        best_idx, C = selector.select(F)
        print(f"NPV weight={w_npv:.1f}: Best={best_idx}, C={C[best_idx]:.4f}")
        

        
    
                

