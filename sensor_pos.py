#!/usr/bin/env python3

import matplotlib.pyplot as plt
import re
import sys
import os

def read_probe_locations(control_dict_path, function_name='sensores'):
    with open(control_dict_path, 'r') as f:
        content = f.read()

    pattern = rf'{function_name}\s*{{(.*?)}}'
    match = re.search(pattern, content, re.DOTALL)
    if not match:
        raise ValueError(f"Function object '{function_name}' not found in {control_dict_path}")
    function_block = match.group(1)

    # Try braces first, then parentheses
    probe_pattern = r'probeLocations\s*\{(.*?)\}\s*;'
    probe_match = re.search(probe_pattern, function_block, re.DOTALL)
    if not probe_match:
        probe_pattern = r'probeLocations\s*\((.*?)\)\s*;'
        probe_match = re.search(probe_pattern, function_block, re.DOTALL)
        if not probe_match:
            raise ValueError("'probeLocations' block not found in the function object")
    probe_block = probe_match.group(1)

    coord_pattern = r'\(([\d.-]+)\s+([\d.-]+)\s+([\d.-]+)\)'
    coord_matches = re.findall(coord_pattern, probe_block)
    if not coord_matches:
        raise ValueError("No valid coordinates found in probeLocations")

    probes = [(float(x), float(y), float(z)) for x, y, z in coord_matches]
    return probes

def plot_with_domain(probes, limits=None, title='Probe Positions with Domain'):
    """
    Plot sensor positions and the domain rectangle.
    limits: [(xmin, xmax), (ymin, ymax)]  – if None, prompt user.
    """
    # If limits not provided, ask the user
    if limits is None:
        print("\n--- Please enter the domain boundaries ---")
        xmin = float(input("X minimum: "))
        xmax = float(input("X maximum: "))
        ymin = float(input("Y minimum: "))
        ymax = float(input("Y maximum: "))
        limits = [(xmin, xmax), (ymin, ymax)]

    fig, ax = plt.subplots(figsize=(10, 10))

    # Draw the domain as a rectangle
    xmin, xmax = limits[0]
    ymin, ymax = limits[1]

    # Plot probes
    x_coords = [p[0] for p in probes]
    y_coords = [p[1] for p in probes]
    ax.scatter(x_coords, y_coords, color='red', s=50, zorder=2, label='Probes')
    for i, (x, y) in enumerate(zip(x_coords, y_coords)):
        ax.annotate(f'{i+1}', (x, y), fontsize=10, ha='right', va='bottom', zorder=3)

    # Set limits with some padding
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)

    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.set_aspect('equal')
    ax.legend()

    info_text = f'Total probes: {len(probes)}'
    ax.text(0.02, 0.98, info_text, transform=ax.transAxes,
            verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    # Parse command line: optionally provide case dir and limits
    # Usage: script.py [case_dir] [xmin xmax ymin ymax]
    args = sys.argv[1:]
    case_dir = args[0] if args else os.getcwd()
    control_dict_path = os.path.join(case_dir, 'system', 'controlDict')

    # Check if limits were given as additional arguments
    if len(args) >= 5:
        try:
            xmin, xmax, ymin, ymax = map(float, args[1:5])
            limits = [(xmin, xmax), (ymin, ymax)]
        except ValueError:
            print("Invalid limits provided. Using interactive input.")
            limits = None
    else:
        limits = None

    try:
        probes = read_probe_locations(control_dict_path, 'sensores')
        plot_with_domain(probes, limits, 'Probe Positions in Fluid Region')
    except FileNotFoundError:
        print(f"Error: controlDict not found at {control_dict_path}")
        sys.exit(1)
    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)