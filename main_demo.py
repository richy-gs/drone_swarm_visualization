"""
Main Demonstration Script
Comprehensive demonstration of all concepts from the paper with visualizations
"""

import numpy as np
import sys
sys.path.append('/home/roli_005/github/drone_swarm_visualization')

from motion_primitives import (
    WaveMotionPrimitive, RigidBodyRotation,
    create_grid_characteristic_vectors, create_helix_characteristic_vectors
)
from trajectory_planning import TrajectoryPlanner, CollisionGraph
from synchronization import MotionSynchronizer
from visualization import SwarmVisualizer


def demo_wave_patterns():
    """
    Demonstrate wave motion patterns (Section II.B and Figure 2)
    """
    print("\n" + "="*70)
    print("DEMONSTRATION 1: Wave Motion Patterns")
    print("="*70)
    
    # Parameters for rectangular surface
    a, b, h = 4.0, 2.0, 1.0  # Surface dimensions
    c = 2.0  # Wave propagation speed
    
    # Create grid of drones
    nx, ny = 7, 7
    N = nx * ny
    characteristic_vectors = create_grid_characteristic_vectors(nx, ny, a, b, h)
    
    print(f"\nSimulating {N} drones on a {a}m x {b}m surface at height {h}m")
    print(f"Wave speed: {c} m/s")
    
    # Define wave modes and amplitudes
    mode_pairs = [(2, 1), (1, 2)]  # Two different wave patterns
    amplitudes = [
        (np.array([0.0, 0.0, 0.3]), np.array([0.0, 0.0, 0.0])),  # Mode (2,1): vertical motion
        (np.array([0.0, 0.0, 0.0]), np.array([0.0, 0.0, 0.2]))   # Mode (1,2): vertical motion
    ]
    
    # Create wave motion primitive
    t0, tf = 0.0, 5.0
    wave = WaveMotionPrimitive(t0, tf, characteristic_vectors, a, b, h, c, 
                               mode_pairs, amplitudes)
    
    print(f"\nWave modes: {mode_pairs}")
    print(f"Computing trajectories from t={t0}s to t={tf}s...")
    
    # Generate trajectories
    time_array = np.linspace(t0, tf, 200)
    trajectories = wave.get_all_trajectories(time_array)
    
    print(f"Trajectories computed: {trajectories.shape}")
    print(f"  - {trajectories.shape[0]} drones")
    print(f"  - {trajectories.shape[1]} time steps")
    
    # Visualize
    viz = SwarmVisualizer(figsize=(16, 10))
    
    # Plot amplitude function
    print("\nGenerating amplitude function visualization...")
    viz.plot_wave_amplitude_function(a, b, mode_pairs[0][0], mode_pairs[0][1],
                                    amplitudes[0][0],
                                    save_path='outputs/wave_amplitude_function.png')
    
    # Plot wave motion snapshots at different times
    print("Generating wave motion snapshots...")
    time_indices = [0, 50, 100, 150]  # Four snapshots
    viz.plot_wave_motion_snapshots(trajectories, time_indices, time_array,
                                  save_path='outputs/wave_snapshots.png')
    
    print("\n✓ Wave pattern demonstration complete!")
    print("  Generated files:")
    print("    - wave_amplitude_function.png")
    print("    - wave_snapshots.png")
    
    return trajectories, time_array, wave


def demo_rigid_body_rotation():
    """
    Demonstrate rigid body rotation (Section II.C and Figure 3)
    """
    print("\n" + "="*70)
    print("DEMONSTRATION 2: Rigid Body Rotation")
    print("="*70)
    
    # Create helix pattern (like a cone)
    n_points = 25
    radius = 1.5
    height = 2.0
    n_turns = 3
    
    print(f"\nSimulating {n_points} drones in helix formation")
    print(f"Helix radius: {radius}m, height: {height}m, turns: {n_turns}")
    
    characteristic_vectors = create_helix_characteristic_vectors(n_points, radius, height, n_turns)
    
    # Define rotation
    rho_o = np.array([2.0, 2.0, 1.0])  # Center position
    
    # Rotation matrix: tilted cone (30 degrees around y-axis)
    angle = np.radians(30)
    R_IBo = np.array([
        [np.cos(angle), 0, np.sin(angle)],
        [0, 1, 0],
        [-np.sin(angle), 0, np.cos(angle)]
    ])
    
    omega_z = 2 * np.pi / 3.0  # One rotation every 3 seconds
    
    print(f"Rotation center: {rho_o}")
    print(f"Angular velocity: {omega_z:.3f} rad/s (period: {2*np.pi/omega_z:.2f}s)")
    
    # Create rotation primitive
    t0, tf = 0.0, 6.0
    rotation = RigidBodyRotation(t0, tf, characteristic_vectors, rho_o, R_IBo, omega_z)
    
    print(f"\nComputing trajectories from t={t0}s to t={tf}s...")
    
    # Generate trajectories
    time_array = np.linspace(t0, tf, 300)
    trajectories = rotation.get_all_trajectories(time_array)
    
    print(f"Trajectories computed: {trajectories.shape}")
    
    # Visualize
    viz = SwarmVisualizer(figsize=(14, 10))
    
    print("Generating rotation visualization...")
    viz.plot_rigid_body_rotation(trajectories, time_array, characteristic_vectors,
                                save_path='outputs/rigid_rotation.png')
    
    print("\n✓ Rigid body rotation demonstration complete!")
    print("  Generated files:")
    print("    - rigid_rotation.png")
    
    return trajectories, time_array, rotation


def demo_transition_planning():
    """
    Demonstrate transition planning between motion primitives (Section III and Figure 4)
    """
    print("\n" + "="*70)
    print("DEMONSTRATION 3: Transition Trajectory Planning")
    print("="*70)
    
    # Create two simple motion patterns
    N = 9  # 3x3 grid
    
    # Pattern 1: Grid formation
    print(f"\nCreating transition between two formations with {N} drones")
    print("Pattern 1: Grid formation")
    positions_start = create_grid_characteristic_vectors(3, 3, 2.0, 2.0, 1.0)
    
    # Pattern 2: Circle formation
    print("Pattern 2: Circle formation")
    theta = np.linspace(0, 2*np.pi, N, endpoint=False)
    positions_end = np.zeros((N, 3))
    positions_end[:, 0] = 1.5 * np.cos(theta) + 2.0
    positions_end[:, 1] = 1.5 * np.sin(theta) + 2.0
    positions_end[:, 2] = 1.5
    
    # Create velocities (assume at rest at start/end of patterns)
    velocities_start = np.zeros((N, 3))
    velocities_end = np.zeros((N, 3))
    
    # Plan transition
    planner = TrajectoryPlanner(polynomial_order=14)
    
    print("\nSolving assignment problem using Hungarian algorithm...")
    ts, te = 0.0, 3.0
    assignment = planner.solve_assignment_problem(
        positions_start, positions_end,
        velocities_start, velocities_end,
        ts, te
    )
    
    print(f"Optimal assignment computed:")
    for i, j in enumerate(assignment):
        print(f"  Drone {i} → Target {j}")
    
    # Generate transition trajectories
    print("\nGenerating minimum-snap transition trajectories...")
    n_samples = 100
    transitions = np.zeros((N, n_samples, 3))
    
    for i in range(N):
        j = assignment[i]
        traj = planner.generate_minimum_snap_trajectory(
            positions_start[i], positions_end[j],
            velocities_start[i], velocities_end[j],
            np.zeros(3), np.zeros(3),
            ts, te, n_samples
        )
        transitions[i] = traj
    
    print(f"Transition trajectories computed: {transitions.shape}")
    
    # Check for collisions
    print("\nChecking for collisions...")
    safety_radius = 0.3
    collision_graph = CollisionGraph(N)
    
    for i in range(N):
        for j in range(i+1, N):
            if planner.check_collision(transitions[i], transitions[j], safety_radius):
                collision_graph.add_collision(i, j)
                print(f"  ⚠ Collision detected between drones {i} and {j}")
    
    if collision_graph.has_collisions():
        print(f"\nResolving {len(collision_graph.edges)} collisions...")
        
        # Adjust trajectories
        priority_order = collision_graph.get_drone_priority_order()
        for drone_idx in priority_order:
            if len(collision_graph.get_outbound_edges(drone_idx)) > 0:
                # Find colliding drones
                for other_idx in range(N):
                    if other_idx != drone_idx:
                        if planner.check_collision(transitions[drone_idx], 
                                                  transitions[other_idx], 
                                                  safety_radius):
                            # Adjust trajectory
                            transitions[drone_idx] = planner.adjust_trajectory_for_collision(
                                transitions[drone_idx],
                                transitions[other_idx],
                                safety_radius,
                                weight_z=2.0
                            )
                collision_graph.remove_outbound_edges(drone_idx)
        
        print("✓ Collisions resolved!")
    else:
        print("✓ No collisions detected!")
    
    # Visualize
    viz = SwarmVisualizer(figsize=(14, 8))
    
    print("\nGenerating transition visualization...")
    viz.plot_transition_trajectories(
        None, transitions,
        collision_info=None,
        save_path='outputs/transition_planning.png'
    )
    
    print("\n✓ Transition planning demonstration complete!")
    print("  Generated files:")
    print("    - transition_planning.png")
    
    return transitions


def demo_motion_synchronization():
    """
    Demonstrate motion synchronization with compensation (Section IV and Figures 5, 6)
    """
    print("\n" + "="*70)
    print("DEMONSTRATION 4: Motion Synchronization")
    print("="*70)
    
    # Create a simple periodic motion
    print("\nSimulating periodic motion with system dynamics...")
    
    synchronizer = MotionSynchronizer()
    
    # Build frequency response lookup table
    print("Building frequency response model...")
    damping_ratio = 0.7
    natural_freq = 10.0
    time_delay = 0.05
    
    synchronizer.build_frequency_lookup_table(
        max_frequency=10.0,
        n_points=100,
        damping_ratio=damping_ratio,
        natural_freq=natural_freq,
        time_delay=time_delay
    )
    
    print(f"System parameters:")
    print(f"  - Damping ratio: {damping_ratio}")
    print(f"  - Natural frequency: {natural_freq} rad/s")
    print(f"  - Time delay: {time_delay} s")
    
    # Plot Bode diagram
    frequencies = np.logspace(-1, 1.5, 100)
    magnitude, phase = synchronizer.simulate_closed_loop_response(
        frequencies, damping_ratio, natural_freq, time_delay
    )
    
    viz = SwarmVisualizer(figsize=(12, 8))
    
    print("\nGenerating Bode plot (frequency response)...")
    viz.plot_frequency_response(frequencies, magnitude, phase,
                               save_path='outputs/frequency_response.png')
    
    # Create a test trajectory (sinusoidal in z-direction)
    print("\nGenerating test trajectory with periodic motion...")
    omega = 2 * np.pi * 1.0  # 1 Hz oscillation
    t0, tf = 0.0, 10.0
    time_array = np.linspace(t0, tf, 400)
    
    # Desired trajectory
    desired_traj = np.zeros((len(time_array), 3))
    desired_traj[:, 2] = 1.0 + 0.5 * np.sin(omega * time_array)  # Oscillate in z
    
    print(f"Test motion: 1 Hz vertical oscillation")
    print(f"Amplitude: 0.5 m, Center: 1.0 m")
    
    # Simulate without compensation
    print("\nSimulating tracking without compensation...")
    actual_uncompensated = synchronizer.simulate_tracking_error(
        desired_traj, time_array,
        damping_ratio, natural_freq, time_delay,
        noise_std=0.005
    )
    
    # Get compensation factors
    kappa, phi = synchronizer.get_compensation_factors(omega)
    print(f"\nCompensation factors for {omega:.2f} rad/s:")
    print(f"  - Amplitude scaling (κ): {kappa:.4f}")
    print(f"  - Phase shift (φ): {np.degrees(phi):.2f}°")
    
    # Create compensated desired trajectory
    compensated_desired = np.zeros_like(desired_traj)
    compensated_desired[:, 2] = 1.0 + kappa * 0.5 * np.sin(omega * time_array + phi)
    
    # Simulate with compensation
    print("Simulating tracking with compensation...")
    actual_compensated = synchronizer.simulate_tracking_error(
        compensated_desired, time_array,
        damping_ratio, natural_freq, time_delay,
        noise_std=0.005
    )
    
    # Compute metrics
    metrics_uncomp = synchronizer.compute_tracking_metrics(desired_traj, actual_uncompensated)
    metrics_comp = synchronizer.compute_tracking_metrics(desired_traj, actual_compensated)
    
    print("\nTracking Performance:")
    print("Without compensation:")
    print(f"  - RMSE: {metrics_uncomp['rmse']:.4f} m")
    print(f"  - Max error: {metrics_uncomp['max_error']:.4f} m")
    print(f"  - Mean error: {metrics_uncomp['mean_error']:.4f} m")
    
    print("With compensation:")
    print(f"  - RMSE: {metrics_comp['rmse']:.4f} m")
    print(f"  - Max error: {metrics_comp['max_error']:.4f} m")
    print(f"  - Mean error: {metrics_comp['mean_error']:.4f} m")
    
    improvement = (1 - metrics_comp['rmse'] / metrics_uncomp['rmse']) * 100
    print(f"\n✓ RMSE improvement: {improvement:.1f}%")
    
    # Visualize tracking performance
    print("\nGenerating tracking performance visualization...")
    viz.plot_tracking_performance(
        time_array, desired_traj,
        actual_uncompensated, actual_compensated,
        save_path='outputs/tracking_performance.png'
    )
    
    print("\n✓ Motion synchronization demonstration complete!")
    print("  Generated files:")
    print("    - frequency_response.png")
    print("    - tracking_performance.png")


def demo_complete_choreography():
    """
    Demonstrate a complete choreography combining multiple elements
    """
    print("\n" + "="*70)
    print("DEMONSTRATION 5: Complete Choreography Simulation")
    print("="*70)
    
    print("\nCreating a multi-primitive choreography...")
    
    # Create a wave pattern
    print("\n1. Wave motion primitive...")
    a, b, h = 3.0, 3.0, 1.0
    nx, ny = 5, 5
    N = nx * ny
    
    characteristic_vectors_wave = create_grid_characteristic_vectors(nx, ny, a, b, h)
    
    mode_pairs = [(1, 1)]
    amplitudes = [(np.array([0.0, 0.0, 0.4]), np.array([0.0, 0.0, 0.0]))]
    c = 2.0
    
    wave = WaveMotionPrimitive(0, 3, characteristic_vectors_wave, a, b, h, c,
                               mode_pairs, amplitudes)
    
    time_wave = np.linspace(0, 3, 120)
    traj_wave = wave.get_all_trajectories(time_wave)
    
    print(f"   Created wave with {N} drones")
    
    # Create a rotation pattern
    print("2. Rotation motion primitive...")
    characteristic_vectors_rot = create_helix_characteristic_vectors(N, 1.2, 1.5, 2)
    
    rho_o = np.array([1.5, 1.5, 1.0])
    R_IBo = np.eye(3)
    omega_z = 2 * np.pi / 2.0
    
    rotation = RigidBodyRotation(3, 6, characteristic_vectors_rot, rho_o, R_IBo, omega_z)
    
    time_rot = np.linspace(3, 6, 120)
    traj_rot = rotation.get_all_trajectories(time_rot)
    
    print(f"   Created rotation with {N} drones")
    
    # Combine trajectories
    print("\n3. Combining primitives...")
    all_time = np.concatenate([time_wave, time_rot])
    all_traj = np.concatenate([traj_wave, traj_rot], axis=1)
    
    print(f"   Total duration: {all_time[-1]:.1f}s")
    print(f"   Total trajectory points: {all_traj.shape[1]}")
    
    # Create animation
    viz = SwarmVisualizer(figsize=(12, 10))
    
    print("\n4. Creating animation...")
    print("   (This may take a moment...)")
    
    try:
        viz.create_3d_animation(
            all_traj, all_time,
            save_path='outputs/choreography_animation.gif',
            interval=50
        )
        print("   ✓ Animation saved!")
    except Exception as e:
        print(f"   Note: Animation creation skipped ({str(e)})")
    
    print("\n✓ Complete choreography demonstration finished!")
    print("  Generated files:")
    print("    - choreography_animation.gif (if animation was created)")


def main():
    """
    Main demonstration function
    Run all demonstrations
    """
    print("\n" + "="*80)
    print(" DRONE SWARM CHOREOGRAPHY - COMPREHENSIVE DEMONSTRATION")
    print(" Based on: 'Fast and In Sync: Periodic Swarm Patterns for Quadrotors'")
    print("="*80)
    
    print("\nThis demonstration will:")
    print("  1. Visualize wave motion patterns (Section II.B)")
    print("  2. Visualize rigid body rotations (Section II.C)")
    print("  3. Demonstrate transition trajectory planning (Section III)")
    print("  4. Show motion synchronization and compensation (Section IV)")
    print("  5. Create a complete choreography animation")
    
    print("\nAll visualizations will be saved to: outputs/")
    
    input("\nPress Enter to begin demonstrations...")
    
    try:
        # Run all demonstrations
        demo_wave_patterns()
        
        demo_rigid_body_rotation()
        
        demo_transition_planning()
        
        demo_motion_synchronization()
        
        demo_complete_choreography()
        
        print("\n" + "="*80)
        print(" ALL DEMONSTRATIONS COMPLETED SUCCESSFULLY!")
        print("="*80)
        
        print("\nGenerated visualizations:")
        print("  1. wave_amplitude_function.png - Wave amplitude spatial distribution")
        print("  2. wave_snapshots.png - Wave motion at different time points")
        print("  3. rigid_rotation.png - Rigid body rotation trajectories")
        print("  4. transition_planning.png - Smooth transitions between patterns")
        print("  5. frequency_response.png - System Bode plot")
        print("  6. tracking_performance.png - Compensation effectiveness")
        print("  7. choreography_animation.gif - Complete performance animation")
        
        print("\n✓ Project demonstration complete!")
        
    except Exception as e:
        print(f"\n❌ Error during demonstration: {str(e)}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()