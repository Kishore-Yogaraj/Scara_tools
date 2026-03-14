import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider
import matplotlib.patches as patches

# --- Initial Parameters ---
L1_init = 200         # Proximal link length (mm)
L2_init = 200         # Distal link length (mm)
dist_motors_init = 100 # Distance between the two base motors (mm)
y_offset_init = 90    # Y-axis offset for the bottom of the target rectangle (mm)

# Target workspace dimensions (e.g., S8 Tablet screen)
rect_w = 250
rect_h = 170

# --- Setup the Plot ---
fig, ax = plt.subplots(figsize=(10, 8))
plt.subplots_adjust(bottom=0.35) # Room for sliders
ax.set_aspect('equal')
ax.set_title("5-Bar SCARA Reachable Workspace", fontsize=14, fontweight='bold')
ax.set_xlabel("X-Axis (mm)")
ax.set_ylabel("Y-Axis (mm)")
ax.grid(True, linestyle='--', alpha=0.6)

# Define the grid resolution to evaluate (higher resolution = slower sliders)
x = np.linspace(-300, 300, 400)
y = np.linspace(0, 450, 300)
X, Y = np.meshgrid(x, y)

def calculate_workspace(L1, L2, motor_dist):
    """Calculates valid workspace enforcing 'elbows out' and singularity limits."""
    L0 = motor_dist / 2.0
    
    # Distance from left motor (-L0, 0) and right motor (L0, 0) to target (X, Y)
    D1 = np.sqrt((X + L0)**2 + Y**2)
    D2 = np.sqrt((X - L0)**2 + Y**2)
    
    # 1. Base Reachability (Can the arms physically reach?)
    reach1 = (D1 <= (L1 + L2)) & (D1 >= abs(L1 - L2))
    reach2 = (D2 <= (L1 + L2)) & (D2 >= abs(L1 - L2))
    valid_reach = reach1 & reach2
    
    # Initialize the mask
    mask = np.zeros_like(X, dtype=bool)
    
    # Ignore divide-by-zero warnings for points outside the reachable donut
    with np.errstate(invalid='ignore', divide='ignore'):
        # Vector angles from motors to the target
        alpha1 = np.arctan2(Y, X + L0)
        alpha2 = np.arctan2(Y, X - L0)
        
        # Interior angles using the Law of Cosines
        beta1 = np.arccos(np.clip((L1**2 + D1**2 - L2**2) / (2 * L1 * D1), -1.0, 1.0))
        beta2 = np.arccos(np.clip((L1**2 + D2**2 - L2**2) / (2 * L1 * D2), -1.0, 1.0))
        
        # Shoulder angles for strictly "Elbows Out" configuration
        # Left arm bends outward (+), Right arm bends outward (-)
        theta1 = alpha1 + beta1  
        theta2 = alpha2 - beta2  
        
        # Calculate actual (X, Y) coordinates of the elbows
        E1x = -L0 + L1 * np.cos(theta1)
        E2x = L0 + L1 * np.cos(theta2)
        
        # 2. Elbows-Out Constraint
        # Prevents the "elbows-in" configuration which risks mechanical interference
        elbows_out = (E1x < X) & (E2x > X)
        
        # 3. Transmission Angle (Singularity Avoidance)
        # Avoid the arms straightening out (180 deg) or folding flat (0 deg)
        # We use a 15-degree safety buffer
        cos_gamma_max = np.cos(np.radians(15)) 
        cos_g1 = (L1**2 + L2**2 - D1**2) / (2 * L1 * L2)
        cos_g2 = (L1**2 + L2**2 - D2**2) / (2 * L1 * L2)
        comfort1 = (np.abs(cos_g1) <= cos_gamma_max)
        comfort2 = (np.abs(cos_g2) <= cos_gamma_max)
        
        # Final Validity Mask
        mask = valid_reach & elbows_out & comfort1 & comfort2
        
    return mask

# --- Initial Rendering ---
mask = calculate_workspace(L1_init, L2_init, dist_motors_init)

# Use a green colormap; invalid points are masked (transparent)
cmap = plt.cm.Greens
cmap.set_under('white', alpha=0)
workspace_plot = ax.imshow(mask, extent=(x.min(), x.max(), y.min(), y.max()), 
                           origin='lower', cmap=cmap, vmin=0.5, alpha=0.5)

# Target rectangle (the area you want the robot to cover)
rect = patches.Rectangle((-rect_w/2, y_offset_init), rect_w, rect_h, 
                         linewidth=2, edgecolor='red', facecolor='none', zorder=10)
ax.add_patch(rect)

# Represent the physical motors
motor_left, = ax.plot([-dist_motors_init/2], [0], 'ko', markersize=8, zorder=11)
motor_right, = ax.plot([dist_motors_init/2], [0], 'ko', markersize=8, zorder=11)

ax.set_xlim(-300, 300)
ax.set_ylim(-20, 450)

# --- UI Sliders ---
ax_color = 'lightgoldenrodyellow'
s_L1 = Slider(plt.axes([0.2, 0.22, 0.6, 0.03], facecolor=ax_color), 'L1 (Proximal)', 100, 300, valinit=L1_init)
s_L2 = Slider(plt.axes([0.2, 0.17, 0.6, 0.03], facecolor=ax_color), 'L2 (Distal)', 100, 300, valinit=L2_init)
s_dist = Slider(plt.axes([0.2, 0.12, 0.6, 0.03], facecolor=ax_color), 'Motor Gap', 50, 250, valinit=dist_motors_init)
s_y_off = Slider(plt.axes([0.2, 0.07, 0.6, 0.03], facecolor=ax_color), 'Rect Offset', 0, 200, valinit=y_offset_init)

def update(val):
    l1 = s_L1.val
    l2 = s_L2.val
    dist = s_dist.val
    y_off = s_y_off.val
    
    # Update logic
    new_mask = calculate_workspace(l1, l2, dist)
    workspace_plot.set_data(new_mask)
    
    rect.set_y(y_off)
    motor_left.set_xdata([-dist/2])
    motor_right.set_xdata([dist/2])
    
    fig.canvas.draw_idle()

s_L1.on_changed(update)
s_L2.on_changed(update)
s_dist.on_changed(update)
s_y_off.on_changed(update)

plt.show()