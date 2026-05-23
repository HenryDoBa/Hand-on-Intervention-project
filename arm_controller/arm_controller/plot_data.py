"""
Plot joint positions, joint velocities, EE position error,
EE trajectory (X-Y), and base trajectory (X-Y) recorded by record_data.py.

Usage:
    python3 plot_data.py /tmp/robot_data.npz
    python3 plot_data.py /tmp/robot_data          # .npz extension added automatically
"""

import sys
import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec


# ── Joint limits (must match your task files) ─────────────────────────────────
JOINT_LIMITS = [
    (-1.57, 1.57),   # q1
    (-1.57, 0.05),   # q2
    (-1.57, 0.05),   # q3
    (-1.57, 1.57),   # q4
]


def load(filepath: str) -> dict:
    if not filepath.endswith('.npz'):
        filepath += '.npz'
    return np.load(filepath)


def plot(filepath: str):
    data = load(filepath)

    time  = data['time']                    # (N,)
    q     = data['joint_positions']         # (N, 4)
    qdot  = data['joint_velocities']        # (N, 4)
    e_ee  = data['ee_errors']               # (N, 3)

    # New fields — gracefully handle old .npz files that don't have them
    ee_actual  = data['ee_actual']  if 'ee_actual'  in data else None   # (N, 3)
    base_poses = data['base_poses'] if 'base_poses' in data else None   # (N, 3)

    joint_colors = ['tab:blue', 'tab:orange', 'tab:green', 'tab:red']
    ee_colors    = ['tab:blue', 'tab:orange', 'tab:green']

    # ── Figure 1: time-series plots ───────────────────────────────────────────
    fig1 = plt.figure(figsize=(13, 11))
    fig1.suptitle('Robot Data — Recorded Run', fontsize=14, fontweight='bold')
    gs1  = gridspec.GridSpec(4, 1, hspace=0.45)

    # Joint positions
    ax1 = fig1.add_subplot(gs1[0])
    for i in range(4):
        ax1.plot(time, q[:, i], color=joint_colors[i], label=f'q{i+1}')
    # Joint limit lines
    for i in range(4):
        lo, hi = JOINT_LIMITS[i]
        ax1.axhline(lo, color=joint_colors[i], linewidth=0.8,
                    linestyle='--', alpha=0.6, label=f'q{i+1} lim')
        ax1.axhline(hi, color=joint_colors[i], linewidth=0.8,
                    linestyle='--', alpha=0.6)
    ax1.set_ylabel('Position (rad)')
    ax1.set_title('Joint Positions  (dashed = joint limits)')
    ax1.legend(ncol=4, loc='upper right', fontsize=7)
    ax1.grid(True, alpha=0.4)

    # Joint velocities
    ax2 = fig1.add_subplot(gs1[1], sharex=ax1)
    for i in range(4):
        ax2.plot(time, qdot[:, i], color=joint_colors[i],
                 label=f'$\\dot{{q}}_{i+1}$')
    ax2.set_ylabel('Velocity (rad/s)')
    ax2.set_title('Joint Velocities')
    ax2.legend(ncol=4, loc='upper right', fontsize=8)
    ax2.grid(True, alpha=0.4)

    # EE error (x, y, z)
    ax3 = fig1.add_subplot(gs1[2], sharex=ax1)
    for i, label in enumerate(['$e_x$', '$e_y$', '$e_z$']):
        ax3.plot(time, e_ee[:, i], color=ee_colors[i], label=label)
    ax3.axhline(0, color='k', linewidth=0.6, linestyle='--')
    ax3.set_ylabel('Error (m)')
    ax3.set_title('End-Effector Position Error  (desired − actual)')
    ax3.legend(ncol=3, loc='upper right', fontsize=8)
    ax3.grid(True, alpha=0.4)

    # EE error norm
    ax4 = fig1.add_subplot(gs1[3], sharex=ax1)
    e_norm = np.linalg.norm(e_ee, axis=1)
    ax4.plot(time, e_norm, color='tab:purple', linewidth=1.5,
             label='$\\|e\\|$')
    ax4.set_ylabel('‖e‖  (m)')
    ax4.set_xlabel('Time (s)')
    ax4.set_title('End-Effector Error Norm')
    ax4.legend(fontsize=8)
    ax4.grid(True, alpha=0.4)

    plt.setp(ax1.get_xticklabels(), visible=False)
    plt.setp(ax2.get_xticklabels(), visible=False)
    plt.setp(ax3.get_xticklabels(), visible=False)

    out1 = os.path.splitext(filepath)[0] + '_timeseries_plot.png'
    fig1.savefig(out1, dpi=150, bbox_inches='tight')
    print(f"Time-series plot saved to '{out1}'")

    # ── Figure 2: trajectory plots ────────────────────────────────────────────
    fig2, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig2.suptitle('Trajectories — Recorded Run', fontsize=14, fontweight='bold')

    # EE trajectory (X-Y plane)
    ax5 = axes[0]
    if ee_actual is not None:
        sc = ax5.scatter(ee_actual[:, 0], ee_actual[:, 1],
                         c=time, cmap='plasma', s=8, label='EE path')
        cbar = fig2.colorbar(sc, ax=ax5)
        cbar.set_label('Time (s)')
        ax5.plot(ee_actual[0, 0],  ee_actual[0, 1],
                 'go', markersize=8, label='Start')
        ax5.plot(ee_actual[-1, 0], ee_actual[-1, 1],
                 'r*', markersize=10, label='End')
    else:
        ax5.text(0.5, 0.5, 'No ee_actual data\n(re-record with updated record_data.py)',
                 ha='center', va='center', transform=ax5.transAxes, color='gray')
    ax5.set_xlabel('X (m)')
    ax5.set_ylabel('Y (m)')
    ax5.set_title('End-Effector Trajectory (X-Y plane)')
    ax5.legend(fontsize=8)
    ax5.set_aspect('equal', adjustable='datalim')
    ax5.grid(True, alpha=0.4)

    # Base trajectory (X-Y plane)
    ax6 = axes[1]
    if base_poses is not None:
        sc2 = ax6.scatter(base_poses[:, 0], base_poses[:, 1],
                          c=time, cmap='viridis', s=8, label='Base path')
        cbar2 = fig2.colorbar(sc2, ax=ax6)
        cbar2.set_label('Time (s)')
        ax6.plot(base_poses[0, 0],  base_poses[0, 1],
                 'go', markersize=8, label='Start')
        ax6.plot(base_poses[-1, 0], base_poses[-1, 1],
                 'r*', markersize=10, label='End')
        # Draw heading arrows every 20 samples
        step = max(1, len(time) // 20)
        for k in range(0, len(time), step):
            theta = base_poses[k, 2]
            ax6.annotate('', xy=(base_poses[k, 0] + 0.05 * np.cos(theta),
                                  base_poses[k, 1] + 0.05 * np.sin(theta)),
                         xytext=(base_poses[k, 0], base_poses[k, 1]),
                         arrowprops=dict(arrowstyle='->', color='steelblue',
                                         lw=1.2))
    else:
        ax6.text(0.5, 0.5, 'No base_poses data\n(re-record with updated record_data.py)',
                 ha='center', va='center', transform=ax6.transAxes, color='gray')
    ax6.set_xlabel('X (m)')
    ax6.set_ylabel('Y (m)')
    ax6.set_title('Mobile Base Trajectory (X-Y plane)\n(arrows = heading direction)')
    ax6.legend(fontsize=8)
    ax6.set_aspect('equal', adjustable='datalim')
    ax6.grid(True, alpha=0.4)

    plt.tight_layout()
    out2 = os.path.splitext(filepath)[0] + '_trajectory_plot.png'
    fig2.savefig(out2, dpi=150, bbox_inches='tight')
    print(f"Trajectory plot saved to '{out2}'")

    plt.show()


if __name__ == '__main__':
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    plot(sys.argv[1])