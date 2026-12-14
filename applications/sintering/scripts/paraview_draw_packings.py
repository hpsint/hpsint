from paraview.simple import *
import argparse
import library
import os
import math
import numpy as np
import re

parser = argparse.ArgumentParser(description='Generate output for a series of packings')
parser.add_argument("-f", "--files", dest="files", nargs='+', required=True, help="Source VTU filenames, can be defined as masks")
parser.add_argument("-o", "--output", type=str, required=False, help="Output folder", default=None)
parser.add_argument("-p", "--mask-particles", type=str, required=False, help="Particles mask regexp", default="my_particles_(.*)")
parser.add_argument("-g", "--mask-grid", type=str, required=False, help="Grid mask regexp", default="my_grid_(.*)")
parser.add_argument("-w", "--width", type=int, required=False, help="Image width", default=2000)
parser.add_argument("-t", "--height", type=int, required=False, help="Image height", default=2000)
parser.add_argument("-x", "--azimuth", type=float, required=False, help="Camera azimuth angle in degrees, measured in the x-y plane from the x-axis towards the y-axis", default=48)
parser.add_argument("-y", "--elevation", type=float, required=False, help="Camera elevation angle in degrees above the x-y plane", default=26)
parser.add_argument("-r", "--resolution", type=int, required=False, help="Spheres resolution", default=32)
parser.add_argument("-s", "--scale-factor", type=int, required=False, help="Glyph scale factor", default=2)
parser.add_argument("-d", "--scale-field", type=str, required=False, help="Glyph scale field", default="radius")
parser.add_argument("-e", "--edge-width", type=int, required=False, help="Bounding box edge width", default=10)
parser.add_argument("-a", "--opacity", type=float, required=False, help="Bounding box opacity", default=0.3)
parser.add_argument("-v", "--advanced", action='store_true', help="Advanced rendering", required=False, default=False)
parser.add_argument("-l", "--hide-axes-labels", action='store_true', help="Do not draw the labels of the orientation axes (their font size cannot be changed in ParaView, so they can be added afterwards)", required=False, default=False)

args = parser.parse_args()

# Get all files to process
vtu_files = library.get_solutions(args.files)

if not vtu_files:
    raise Exception("The files list is empty, nothing to plot")

# Sort vtu files
pattern_particles = re.compile(args.mask_particles)
pattern_grid = re.compile(args.mask_grid)

vtu_pairs = {}
for file in vtu_files:
    fname = os.path.splitext(os.path.basename(file))[0]
    mp = pattern_particles.match(fname)
    mg = pattern_grid.match(fname)

    if mp and mg:
        raise Exception("Something is not OK with naming of your files")

    if mp:
        pack_name = mp.group(1)
        if not pack_name in vtu_pairs:
            vtu_pairs[pack_name] = {"grid": None, "particles": None}
        vtu_pairs[pack_name]["particles"] = file

    if mg:
        pack_name = mg.group(1)
        if not pack_name in vtu_pairs:
            vtu_pairs[pack_name] = {"grid": None, "particles": None}
        vtu_pairs[pack_name]["grid"] = file

# Check if all pairs have packing at least
for key, data in vtu_pairs.items():
    if not data["particles"]:
        raise Exception("No particles file for packing {}".format(key))
    if not data["grid"]:
        raise Exception("No grid file for packing {}".format(key))

# Output folder path
if args.output:
    pathlib.Path(args.output).mkdir(parents=True, exist_ok=True)
    output_folder = args.output
else:
    output_folder = None

# Track the largest bounding box
max_extent = -1
largest_vtu_key = None

# Store glyphs for later rendering
scenes_list = {}

# Create a render view
renderView = CreateView('RenderView')

def set_camera_direction(view, azimuth_degrees, elevation_degrees):
    """Place the camera on the given direction (z is up) keeping the distance to the focal point.

    The azimuth is measured in the x-y plane from the x-axis towards the y-axis, the elevation
    is the angle above the x-y plane. For the default angles the x-axis points to the left and
    to the viewer, the y-axis to the right and to the viewer, and the z-axis upwards.
    """
    azimuth = math.radians(azimuth_degrees)
    elevation = math.radians(elevation_degrees)

    focal_point = np.array(view.CameraFocalPoint)
    distance = np.linalg.norm(np.array(view.CameraPosition) - focal_point)

    direction = np.array([
        math.cos(azimuth) * math.cos(elevation),
        math.sin(azimuth) * math.cos(elevation),
        math.sin(elevation)
    ])

    view.CameraPosition = list(focal_point + distance * direction)
    view.CameraViewUp = [0, 0, 1]

def compute_bounding_box_with_radius(data_source):
    """Compute axis-aligned bounding box expanded by 'radius'."""
    data_source.UpdatePipeline()
    info = servermanager.Fetch(data_source)
    
    points = np.array(info.GetPoints().GetData())
    radius_array = np.array(info.GetPointData().GetArray("radius"))
    
    # Expand each point by its radius
    min_coords = np.min(points - radius_array[:, None], axis=0)
    max_coords = np.max(points + radius_array[:, None], axis=0)
    
    return min_coords, max_coords

for key, data in vtu_pairs.items():
    file_particles = data["particles"]
    file_grid = data["grid"]

    # Read VTU files
    particles = XMLUnstructuredGridReader(FileName=[file_particles])
    grid = XMLUnstructuredGridReader(FileName=[file_grid])

    # Compute bounding box with radius
    try:
        min_coords, max_coords = compute_bounding_box_with_radius(particles)
    except Exception as e:
        print(f"Skipping {key}: {e}")
        continue

    extent_vector = max_coords - min_coords
    bbox_diagonal = np.linalg.norm(extent_vector)

    # Apply Glyph filter
    glyph = Glyph(Input=particles, GlyphType='Sphere')
    glyph.ScaleArray = args.scale_field
    glyph.ScaleFactor = args.scale_factor
    glyph.GlyphMode = 'All Points'
    
    # Set sphere resolution
    glyph.GlyphType.ThetaResolution = args.resolution
    glyph.GlyphType.PhiResolution = args.resolution

    # Extract edges
    edges = ExtractEdges(Input=grid)

    scenes_list[key] = (glyph, grid, edges)

    if bbox_diagonal > max_extent:
        max_extent = bbox_diagonal
        largest_vtu_key = key

# Show packing
def show_packing(key):
    display_particles = Show(scenes_list[key][0], renderView)
    #display_particles.DiffuseColor = [0, 0, 1]
    display_grid = Show(scenes_list[key][1], renderView)
    display_grid.Opacity = args.opacity
    display_edges = Show(scenes_list[key][2], renderView)
    display_edges.DiffuseColor = [0, 0, 0]  # black edges
    display_edges.LineWidth = args.edge_width

# Show packing
def hide_packing(key):
    Hide(scenes_list[key][0], renderView)
    Hide(scenes_list[key][1], renderView)
    Hide(scenes_list[key][2], renderView)

# Show the orientation axes in the lower left corner with black labels to be visible on a white page
renderView.OrientationAxesVisibility = 1
renderView.OrientationAxesLabelColor = [0, 0, 0]
renderView.OrientationAxesOutlineColor = [0, 0, 0]
if args.hide_axes_labels:
    renderView.OrientationAxesXLabelText = ""
    renderView.OrientationAxesYLabelText = ""
    renderView.OrientationAxesZLabelText = ""

# Set view to fit the largest bounding box
show_packing(largest_vtu_key)
renderView.ResetCamera()

# Optional: tighten zoom (lower view angle = more zoomed out)
renderView.CameraViewAngle = 30  # default is ~30–45

# Place the camera such that x points to the left, y to the right and z upwards
set_camera_direction(renderView, args.azimuth, args.elevation)
renderView.ResetCamera()

# Save camera settings
camera_position = renderView.CameraPosition
camera_focal_point = renderView.CameraFocalPoint
camera_view_up = renderView.CameraViewUp

# Enable ray tracing and ambient occlusion
renderView.BackEnd = 'OSPRay raycaster'
if args.advanced:
    renderView.EnableRayTracing = 1
    renderView.Shadows = 0  # Optional: turn off shadows if not needed
    renderView.UseAmbientOcclusion = 1
    #renderView.AmbientSamples = 10  # Typical range: 5–20

# Enable tone mapping
renderView.UseToneMapping = 1
#renderView.ToneMappingType = 3 # Clamp = 0, Reinhard = 1, Exponential = 2, GenericFilmic = 3, NeutralPBR = 4
renderView.Exposure = 1.0  # Higher = brighter; try values like 0.8–1.5

# Function to output a packing
def output_packing(key):
    data = vtu_pairs[key]
    file_particles = data["particles"]
    file_grid = data["grid"]

    Render()
    image_name = key + ".png"

    local_output_folder = output_folder
    if not local_output_folder:
        local_output_folder = os.path.dirname(file_particles)

    SaveScreenshot(os.path.join(local_output_folder, image_name), renderView, TransparentBackground=1, ImageResolution=[args.width, args.height])

# Output at first the largest one
output_packing(largest_vtu_key)

hide_packing(largest_vtu_key)

# Render and save images with consistent camera settings
for key, data in scenes_list.items():
    if key == largest_vtu_key:
        continue

    show_packing(key)

    renderView.CameraPosition = camera_position
    renderView.CameraFocalPoint = camera_focal_point
    renderView.CameraViewUp = camera_view_up
    
    output_packing(key)

    hide_packing(key)

Delete(renderView)
