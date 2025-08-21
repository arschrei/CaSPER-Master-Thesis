import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from mpl_toolkits.mplot3d import Axes3D
from matplotlib.colors import LinearSegmentedColormap

# Define the two base metrics
def metric1(a: float, b: float):
    """
    Computes the first metric based on the absolute values of a and b.
    Args:
        a (float): First metric value.
        b (float): Second metric value.
    Returns:
        float: Computed metric value.
    """
    return 1 - (np.abs(a) + np.abs(b)) / 2

def metric2(a: float, b: float):
    """
    Computes the second metric based on the sum of a and b.
    Args:
        a (float): First metric value.
        b (float): Second metric value.
    Returns:
        float: Computed metric value.
    """
    return (1 - (a + b) / 2) / 2

# Define the FPI metric as weighted average of the two metrics
def FPI(a: float, b: float, w: float = 0.5):
    """
    Computes the FairPath Index (FPI) based on two metrics.
    Args:
        a (float): First metric value.
        b (float): Second metric value.
        w (float): Weight for the first metric (default is 0.5).
    Returns:
        float: Computed FairPath Index value.
    """
    # Normalize the metrics to the whole range [0, 1]
    den = w + (1 - w) / 2
    return (w * metric1(a, b) + (1 - w) * metric2(a, b))/den

# Define an altenative for the FPI metric as weighted average of the two metrics
def FPI_2(a: float, b: float, w: float = 1/3):
    """
    Computes an alternative for the FairPath Index (FPI) based on two metrics.
    Args:
        a (float): First metric value.
        b (float): Second metric value.
        w (float): Weight for the first metric (default is 1/3).
    Returns:
        float: Computed alternative FairPath Index value.
    """
 
    return w/(1 - w) * metric1(a, b) + metric2(a, b)


# Visualization

# Define colors at specific points for smooth transitions
colors = [
    (0.0, "darkred"),      # start deep red at 0.0
    (0.6, "red"),          # red at 0.6
    (0.75, "yellow"),      # yellow around middle of 0.6-0.9
    (0.85, "lightgreen"),  # light green near 0.85
    (1.0, "green")         # green at 1.0
]
cmap = LinearSegmentedColormap.from_list("smooth_custom", colors)

def surface_plot_fpi(A, B, FPI_vals):
    """
    Plots the surface plot of the FairPath Index (FPI).
    Args:
        A (np.ndarray): Meshgrid of z_1 values.
        B (np.ndarray): Meshgrid of z_2 values.
        FPI_vals (np.ndarray): Computed FPI values over the grid.
    """
    # Create a 3D figure
    fig = plt.figure(figsize=(10, 7))
    ax = fig.add_subplot(111, projection='3d')

    # Plot the surface
    surface = ax.plot_surface(A, B, FPI_vals, cmap=cmap)

    # Set labels and title
    ax.set_title("FairPath Index (FPI) over [-1, 1] × [-1, 1]")
    ax.set_xlabel("z_1")
    ax.set_ylabel("z_2")
    ax.set_zlabel("FPI(z_1, z_2)")

    # Add color bar
    fig.colorbar(surface, ax=ax, ticks=np.linspace(0, 1, 11), label='FPI(z_1, z_2)', shrink=0.5)

    # Adjust layout
    plt.tight_layout()

    # Save the plot
    plt.savefig('results\\plots\\FairPathIndex\\fpi_surface.png', dpi=300, bbox_inches='tight')


def contour_plot_fpi(A, B, FPI_vals):
    """
    Plots the contour plot of the FairPath Index (FPI).
    Args:
        A (np.ndarray): Meshgrid of z_1 values.
        B (np.ndarray): Meshgrid of z_2 values.
        FPI_vals (np.ndarray): Computed FPI values over the grid.
    """
    # Create a contour plot
    plt.figure(figsize=(8, 6))
    contour = plt.contourf(A, B, FPI_vals, levels=50, cmap=cmap, vmin=0, vmax=1)
    # Add colorbar with label
    plt.colorbar(contour, label='FPI(z_1, z_2)', ticks=np.linspace(0, 1, 11))
    # Add contour lines at different levels
    levels = [0.2, 0.4, 0.6, 0.8, 0.9, 0.95]
    contour_lines = plt.contour(A, B, FPI_vals, levels=levels, colors='black', linewidths=1.5)
    # Add labels to contour lines
    plt.clabel(contour_lines, inline=True, fontsize=8, fmt='%.2f', colors='black')
    # plt.title("Contour Plot of FairPath Index (FPI) over [-1, 1] × [-1, 1]")
    plt.xlabel("z_1")
    plt.ylabel("z_2")
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout()
    # Add horizontal and vertical lines at z_1=0 and z_2=0
    plt.axhline(0, color='black', linewidth=0.5, linestyle='--')
    plt.axvline(0, color='black', linewidth=0.5, linestyle='--')
    # Save the contour plot
    plt.savefig('results\\plots\\FairPathIndex\\fpi_contour.png', dpi=300, bbox_inches='tight')

def surface_plot_fpi_2(A, B, FPI_2_vals):
    """
    Plots the surface plot of the alternative FairPath Index (FPI_2).
    Args:
        A (np.ndarray): Meshgrid of z_1 values.
        B (np.ndarray): Meshgrid of z_2 values.
        FPI_2_vals (np.ndarray): Computed FPI_2 values over the grid.
    """
    # Create a 3D figure
    fig = plt.figure(figsize=(10, 7))
    ax = fig.add_subplot(111, projection='3d')

    # Plot the surface
    surface = ax.plot_surface(A, B, FPI_2_vals, cmap=cmap)

    # Set labels and title
    ax.set_title("FairPath Index alternative (FPI_2) over [-1, 1] × [-1, 1]")
    ax.set_xlabel("z_1")
    ax.set_ylabel("z_2")
    ax.set_zlabel("FPI_2(z_1, z_2)")

    # Add color bar
    fig.colorbar(surface, ax=ax, ticks=np.linspace(0, 1, 11), label='FPI_2(z_1, z_2)', shrink=0.5)

    # Adjust layout
    plt.tight_layout()

    # Save the plot
    plt.savefig('results\\plots\\FairPathIndex\\fpi_2_surface.png', dpi=300, bbox_inches='tight')

def contour_plot_fpi_2(A, B, FPI_2_vals):
    """
    Plots the contour plot of the alternative FairPath Index (FPI_2).
    Args:
        A (np.ndarray): Meshgrid of z_1 values.
        B (np.ndarray): Meshgrid of z_2 values.
        FPI_2_vals (np.ndarray): Computed FPI_2 values over the grid.
    """
    # Create a contour plot
    plt.figure(figsize=(8, 6))
    contour = plt.contourf(A, B, FPI_2_vals, levels=50, cmap=cmap, vmin=0, vmax=1)
    # Add colorbar with label
    plt.colorbar(contour, label='FPI_2(z_1, z_2)', ticks=np.linspace(0, 1, 11))
    # Add contour lines at different levels
    levels = [0.2, 0.4, 0.6, 0.8, 0.9, 0.95]
    contour_lines = plt.contour(A, B, FPI_2_vals, levels=levels, colors='black', linewidths=1.5)
    # Add labels to contour lines
    plt.clabel(contour_lines, inline=True, fontsize=8, fmt='%.2f', colors='black')
    # plt.title("Contour Plot of FairPath Index (FPI) over [-1, 1] × [-1, 1]")
    plt.xlabel("z_1")
    plt.ylabel("z_2")
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout()
    # Add horizontal and vertical lines at z_1=0 and z_2=0
    plt.axhline(0, color='black', linewidth=0.5, linestyle='--')
    plt.axvline(0, color='black', linewidth=0.5, linestyle='--')
    # Save the contour plot
    plt.savefig('results\\plots\\FairPathIndex\\fpi_2_contour.png', dpi=300, bbox_inches='tight')

def contour_plot_m1(A, B, m1_vals):
    """
    Plots the contour plot of Measure 1.
    Args:
        A (np.ndarray): Meshgrid of z_1 values.
        B (np.ndarray): Meshgrid of z_2 values.
        m1_vals (np.ndarray): Computed Measure 1 values over the grid.
    """
    # Create a contour plot
    plt.figure(figsize=(8, 6))
    contour = plt.contourf(A, B, m1_vals, levels=50, cmap=cmap, vmin=0, vmax=1)
    # Add colorbar with label
    plt.colorbar(contour, label='M1(z_1, z_2)', ticks=np.linspace(0, 1, 11))
    # Add contour lines at different levels
    levels = [0.2, 0.4, 0.6, 0.8, 0.9, 0.95]
    contour_lines = plt.contour(A, B, m1_vals, levels=levels, colors='black', linewidths=1.5)
    # Add labels to contour lines
    plt.clabel(contour_lines, inline=True, fontsize=8, fmt='%.2f', colors='black')
    # plt.title("Contour Plot of Measure 1 over [-1, 1] × [-1, 1]")
    plt.xlabel("z_1")
    plt.ylabel("z_2")
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout()
    # Add horizontal and vertical lines at z_1=0 and z_2=0
    plt.axhline(0, color='black', linewidth=0.5, linestyle='--')
    plt.axvline(0, color='black', linewidth=0.5, linestyle='--')
    # Save the contour plot
    plt.savefig('results\\plots\\FairPathIndex\\m1_contour.png', dpi=300, bbox_inches='tight')

def contour_plot_m2(A, B, m2_vals):
    """
    Plots the contour plot of Measure 2.
    Args:
        A (np.ndarray): Meshgrid of z_1 values.
        B (np.ndarray): Meshgrid of z_2 values.
        m2_vals (np.ndarray): Computed Measure 2 values over the grid.
    """
    # Create a contour plot
    plt.figure(figsize=(8, 6))
    contour = plt.contourf(A, B, m2_vals, levels=50, cmap=cmap, vmin=0, vmax=1)
    # Add colorbar with label
    plt.colorbar(contour, label='M2(z_1, z_2)', ticks=np.linspace(0, 1, 11))
    # Add contour lines at different levels
    levels = [0.2, 0.4, 0.6, 0.8, 0.9, 0.95]
    contour_lines = plt.contour(A, B, m2_vals, levels=levels, colors='black', linewidths=1.5)
    # Add labels to contour lines
    plt.clabel(contour_lines, inline=True, fontsize=8, fmt='%.2f', colors='black')
    # plt.title("Contour Plot of Measure 2 over [-1, 1] × [-1, 1]")
    plt.xlabel("z_1")
    plt.ylabel("z_2")
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout()
    # Add horizontal and vertical lines at z_1=0 and z_2=0
    plt.axhline(0, color='black', linewidth=0.5, linestyle='--')
    plt.axvline(0, color='black', linewidth=0.5, linestyle='--')
    # Save the contour plot
    plt.savefig('results\\plots\\FairPathIndex\\m2_contour.png', dpi=300, bbox_inches='tight')

if __name__ == "__main__":
    # Create meshgrid of a and b values in [-1, 1]
    a_vals = np.linspace(-1, 1, 100)
    b_vals = np.linspace(-1, 1, 100)
    A, B = np.meshgrid(a_vals, b_vals)

    # Compute FPI values over the grid
    FPI_vals = FPI(A, B)
    # Plot the surface and contour plots
    surface_plot_fpi(A, B, FPI_vals)
    contour_plot_fpi(A, B, FPI_vals)
    print("[INFO] FairPath Index (FPI) plots saved in 'results/plots/FairPathIndex'.")

    # Compute alternative FPI values over the grid
    FPI_2_vals = FPI_2(A, B)
    # Plot the surface and contour plots
    surface_plot_fpi_2(A, B, FPI_2_vals)
    contour_plot_fpi_2(A, B, FPI_2_vals)
    print("[INFO] FairPath Index alternative (FPI_2) plots saved in 'results/plots/FairPathIndex'.")

    # Compute Measure 1 values over the grid
    m1_vals = metric1(A, B)
    # Plot the contour plot for Measure 1
    contour_plot_m1(A, B, m1_vals)
    print("[INFO] Measure 1 contour plot saved in 'results/plots/FairPathIndex'.")

    # Compute Measure 2 values over the grid
    m2_vals = metric2(A, B)
    # Plot the contour plot for Measure 2
    contour_plot_m2(A, B, m2_vals)
    print("[INFO] Measure 2 contour plot saved in 'results/plots/FairPathIndex'.")
