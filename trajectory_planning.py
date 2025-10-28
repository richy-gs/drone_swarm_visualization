"""
Trajectory Planning Module
Implements transition trajectory planning between motion primitives
Based on Section III of the paper
"""

import numpy as np
from scipy.optimize import linear_sum_assignment, minimize
from typing import Tuple, List, Optional


class TrajectoryPlanner:
    """
    Plans smooth transitions between motion primitives
    """
    
    def __init__(self, polynomial_order: int = 14):
        """
        Initialize trajectory planner
        
        Parameters:
        -----------
        polynomial_order : int
            Order P of polynomial trajectories
        """
        self.P = polynomial_order
    
    def compute_assignment_cost(self, r_start: np.ndarray, r_end: np.ndarray,
                               v_start: np.ndarray, v_end: np.ndarray,
                               ts: float, te: float) -> float:
        """
        Compute assignment cost J_a(r_alpha, r_beta) using simplified minimum snap
        Based on Equation (8)
        
        Parameters:
        -----------
        r_start, r_end : np.ndarray
            Start and end positions (3D)
        v_start, v_end : np.ndarray
            Start and end velocities (3D)
        ts, te : float
            Start and end times
            
        Returns:
        --------
        cost : float
            Assignment cost (integral of squared snap)
        """
        duration = te - ts
        
        # For a minimum snap trajectory with position and velocity constraints,
        # we can compute the cost analytically
        # This is a simplified version - full implementation would solve the QP
        
        # Position difference
        delta_pos = np.linalg.norm(r_end - r_start)
        
        # Velocity difference
        delta_vel = np.linalg.norm(v_end - v_start)
        
        # Heuristic cost based on distance and velocity changes
        # Higher order derivatives are approximated
        cost = delta_pos**2 / duration**3 + delta_vel**2 / duration
        
        return cost
    
    def solve_assignment_problem(self, positions_start: np.ndarray, 
                                 positions_end: np.ndarray,
                                 velocities_start: np.ndarray,
                                 velocities_end: np.ndarray,
                                 ts: float, te: float) -> np.ndarray:
        """
        Solve the linear assignment problem using Hungarian algorithm
        Based on Equation (7)
        
        Parameters:
        -----------
        positions_start : np.ndarray
            Starting positions for N drones (N, 3)
        positions_end : np.ndarray
            Target positions for N drones (N, 3)
        velocities_start : np.ndarray
            Starting velocities (N, 3)
        velocities_end : np.ndarray
            Target velocities (N, 3)
        ts, te : float
            Start and end times
            
        Returns:
        --------
        assignment : np.ndarray
            Assignment array where assignment[i] = j means drone i goes to position j
        """
        N = len(positions_start)
        
        # Build cost matrix
        cost_matrix = np.zeros((N, N))
        for i in range(N):
            for j in range(N):
                cost_matrix[i, j] = self.compute_assignment_cost(
                    positions_start[i], positions_end[j],
                    velocities_start[i], velocities_end[j],
                    ts, te
                )
        
        # Solve using Hungarian algorithm
        row_ind, col_ind = linear_sum_assignment(cost_matrix)
        
        return col_ind
    
    def generate_minimum_snap_trajectory(self, p_start: np.ndarray, p_end: np.ndarray,
                                         v_start: np.ndarray, v_end: np.ndarray,
                                         a_start: np.ndarray, a_end: np.ndarray,
                                         ts: float, te: float,
                                         n_samples: int = 100) -> np.ndarray:
        """
        Generate minimum snap trajectory satisfying boundary conditions
        Based on Equation (9) and (10)
        
        Parameters:
        -----------
        p_start, p_end : np.ndarray
            Start and end positions (3D)
        v_start, v_end : np.ndarray
            Start and end velocities (3D)
        a_start, a_end : np.ndarray
            Start and end accelerations (3D)
        ts, te : float
            Start and end times
        n_samples : int
            Number of trajectory samples
            
        Returns:
        --------
        trajectory : np.ndarray
            Array of shape (n_samples, 3) containing trajectory points
        """
        duration = te - ts
        t = np.linspace(0, duration, n_samples)
        
        # We'll use a quintic (5th order) polynomial for each dimension
        # This gives us 6 coefficients per dimension, allowing us to specify:
        # position, velocity, and acceleration at start and end
        
        trajectory = np.zeros((n_samples, 3))
        
        for dim in range(3):
            # Solve for coefficients using boundary conditions
            # p(t) = a0 + a1*t + a2*t² + a3*t³ + a4*t⁴ + a5*t⁵
            
            # Construct constraint matrix
            A = np.array([
                [1, 0, 0, 0, 0, 0],  # p(0) = p_start
                [0, 1, 0, 0, 0, 0],  # v(0) = v_start
                [0, 0, 2, 0, 0, 0],  # a(0) = a_start
                [1, duration, duration**2, duration**3, duration**4, duration**5],  # p(T)
                [0, 1, 2*duration, 3*duration**2, 4*duration**3, 5*duration**4],  # v(T)
                [0, 0, 2, 6*duration, 12*duration**2, 20*duration**3]  # a(T)
            ])
            
            b = np.array([p_start[dim], v_start[dim], a_start[dim],
                         p_end[dim], v_end[dim], a_end[dim]])
            
            # Solve for coefficients
            coeffs = np.linalg.solve(A, b)
            
            # Evaluate polynomial
            for i, time in enumerate(t):
                trajectory[i, dim] = sum(coeffs[j] * time**j for j in range(6))
        
        return trajectory
    
    def check_collision(self, traj1: np.ndarray, traj2: np.ndarray, 
                       safety_radius: float) -> bool:
        """
        Check if two trajectories collide
        
        Parameters:
        -----------
        traj1, traj2 : np.ndarray
            Trajectories to check (n_samples, 3)
        safety_radius : float
            Minimum safe distance
            
        Returns:
        --------
        collision : bool
            True if trajectories collide
        """
        distances = np.linalg.norm(traj1 - traj2, axis=1)
        return np.any(distances < safety_radius)
    
    def adjust_trajectory_for_collision(self, traj: np.ndarray, 
                                       obstacle_traj: np.ndarray,
                                       safety_radius: float,
                                       weight_z: float = 2.0) -> np.ndarray:
        """
        Adjust trajectory to avoid collision by modifying it
        Based on Equation (11) - simplified version
        
        Parameters:
        -----------
        traj : np.ndarray
            Trajectory to adjust (n_samples, 3)
        obstacle_traj : np.ndarray
            Obstacle trajectory (n_samples, 3)
        safety_radius : float
            Minimum safe distance
        weight_z : float
            Weight for z-direction adjustments (prefer vertical dodging)
            
        Returns:
        --------
        adjusted_traj : np.ndarray
            Collision-free trajectory
        """
        adjusted = traj.copy()
        n_samples = len(traj)
        
        for i in range(n_samples):
            diff = adjusted[i] - obstacle_traj[i]
            dist = np.linalg.norm(diff)
            
            if dist < safety_radius:
                # Push away from obstacle
                direction = diff / (dist + 1e-6)
                
                # Prefer movement in z direction
                direction[2] *= weight_z
                direction = direction / (np.linalg.norm(direction) + 1e-6)
                
                # Move to safe distance
                adjustment = direction * (safety_radius - dist) * 1.2
                adjusted[i] += adjustment
                
                # Smooth out the adjustment over neighboring points
                if i > 0:
                    adjusted[i-1] += adjustment * 0.5
                if i < n_samples - 1:
                    adjusted[i+1] += adjustment * 0.5
        
        return adjusted


class CollisionGraph:
    """
    Graph representation of collisions between drone trajectories
    """
    
    def __init__(self, n_drones: int):
        """
        Initialize collision graph
        
        Parameters:
        -----------
        n_drones : int
            Number of drones
        """
        self.n_drones = n_drones
        self.edges = []  # List of (i, j) tuples indicating collision
    
    def add_collision(self, drone_i: int, drone_j: int):
        """Add collision edge"""
        if drone_i > drone_j:  # Only store i > j
            self.edges.append((drone_i, drone_j))
    
    def get_outbound_edges(self, drone_idx: int) -> List[int]:
        """Get list of drones that this drone collides with"""
        return [j for i, j in self.edges if i == drone_idx]
    
    def remove_outbound_edges(self, drone_idx: int):
        """Remove all outbound edges from a drone"""
        self.edges = [(i, j) for i, j in self.edges if i != drone_idx]
    
    def has_collisions(self) -> bool:
        """Check if any collisions remain"""
        return len(self.edges) > 0
    
    def get_drone_priority_order(self) -> List[int]:
        """Get drones sorted by number of collisions (descending)"""
        collision_counts = [len(self.get_outbound_edges(i)) for i in range(self.n_drones)]
        return sorted(range(self.n_drones), key=lambda i: collision_counts[i], reverse=True)