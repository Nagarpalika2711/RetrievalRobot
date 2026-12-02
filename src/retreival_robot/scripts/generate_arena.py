#!/usr/bin/env python3
"""Generate a synchronized 50x50 m Gazebo arena, 100 landmarks, and ROS map.

Outputs (relative to the ROS package root):
  worlds/retrieval_landmarks.sdf
  maps/landmarks.json
  maps/retrieval_map.pgm
  maps/retrieval_map.yaml

Requires Python 3 standard library only.
"""

import json
import math
import random
from pathlib import Path
from xml.etree import ElementTree as ET

# ----- Configuration -----
WORLD_NAME = "retrieval_landmarks"
WORLD_SIZE = 50.0
HALF_SIZE = WORLD_SIZE / 2.0
MAP_RESOLUTION = 0.05
CYLINDER_COUNT = 100
CYLINDER_RADIUS = 0.25
CYLINDER_HEIGHT = 1.0
WALL_THICKNESS = 0.20
WALL_HEIGHT = 1.5
MAP_INFLATION_RADIUS = 0.0  # Keep raw occupancy; planner inflates separately.
RANDOM_SEED = 42
SPAWN_CLEAR_RADIUS = 2.5

# Output location: script lives at PACKAGE_ROOT/scripts/generate_arena.py
PACKAGE_ROOT = Path(__file__).resolve().parent.parent
WORLD_PATH = PACKAGE_ROOT / "worlds" / f"{WORLD_NAME}.sdf"
MAPS_DIR = PACKAGE_ROOT / "maps"
JSON_PATH = MAPS_DIR / "landmarks.json"
PGM_PATH = MAPS_DIR / "retrieval_map.pgm"
YAML_PATH = MAPS_DIR / "retrieval_map.yaml"

# Gazebo visual colors (NOT measured by the geometric cylinder detector)
COLORS = [
    (0.90, 0.25, 0.25), (0.20, 0.70, 0.35),
    (0.20, 0.45, 0.90), (0.95, 0.75, 0.15),
    (0.70, 0.35, 0.85), (0.20, 0.80, 0.80),
]


def child(parent, tag, text=None, **attributes):
    node = ET.SubElement(parent, tag, attributes)
    if text is not None:
        node.text = str(text)
    return node


def pose_text(x, y, z):
    return f"{x:.5f} {y:.5f} {z:.5f} 0 0 0"


def box_model(world, name, x, y, z, size_x, size_y, size_z, color):
    model = child(world, "model", name=name)
    child(model, "static", "true")
    child(model, "pose", pose_text(x, y, z))
    link = child(model, "link", name="body")
    for element_name in ("collision", "visual"):
        obj = child(link, element_name, name=element_name)
        geometry = child(obj, "geometry")
        box = child(geometry, "box")
        child(box, "size", f"{size_x:.4f} {size_y:.4f} {size_z:.4f}")
        if element_name == "visual":
            material = child(obj, "material")
            rgba = " ".join(f"{v:.3f}" for v in (*color, 1.0))
            child(material, "ambient", rgba)
            child(material, "diffuse", rgba)


def cylinder_model(world, landmark):
    name = f"cylinder_{landmark['id']:03d}"
    model = child(world, "model", name=name)
    child(model, "static", "true")
    child(model, "pose", pose_text(landmark["x"], landmark["y"], CYLINDER_HEIGHT / 2))
    link = child(model, "link", name="body")
    for element_name in ("collision", "visual"):
        obj = child(link, element_name, name=element_name)
        geometry = child(obj, "geometry")
        cyl = child(geometry, "cylinder")
        child(cyl, "radius", f"{CYLINDER_RADIUS:.4f}")
        child(cyl, "length", f"{CYLINDER_HEIGHT:.4f}")
        if element_name == "visual":
            rgb = landmark["color_rgb"]
            material = child(obj, "material")
            rgba = " ".join(f"{v:.3f}" for v in (*rgb, 1.0))
            child(material, "ambient", rgba)
            child(material, "diffuse", rgba)
    return model


def generate_landmarks():
    """100 landmarks, evenly spread with small deterministic offsets."""
    rng = random.Random(RANDOM_SEED)
    grid_side = int(math.isqrt(CYLINDER_COUNT))
    if grid_side * grid_side != CYLINDER_COUNT:
        raise ValueError("CYLINDER_COUNT must be a perfect square for this generator")

    # Positions are at least ~2.25 m from each map boundary.
    step = (WORLD_SIZE - 5.0) / grid_side
    landmarks = []
    for row in range(grid_side):
        for col in range(grid_side):
            x = -HALF_SIZE + 2.5 + (col + 0.5) * step
            y = -HALF_SIZE + 2.5 + (row + 0.5) * step
            x += rng.uniform(-0.40, 0.40)
            y += rng.uniform(-0.40, 0.40)
            # For current 10x10 distribution this is normally already clear.
            # Move any rare spawn-conflicting point outward radially.
            r = math.hypot(x, y)
            min_radius = SPAWN_CLEAR_RADIUS + CYLINDER_RADIUS
            if r < min_radius:
                if r < 1e-8:
                    x, y, r = min_radius, 0.0, min_radius
                else:
                    x *= min_radius / r
                    y *= min_radius / r
            color = COLORS[len(landmarks) % len(COLORS)]
            landmarks.append({
                "id": len(landmarks) + 1,
                "x": round(x, 4),
                "y": round(y, 4),
                "radius": CYLINDER_RADIUS,
                "height": CYLINDER_HEIGHT,
                "color_rgb": list(color),
                "color": list(color),
            })
    return landmarks


def generate_world(landmarks):
    sdf = ET.Element("sdf", version="1.9")
    world = child(sdf, "world", name=WORLD_NAME)

    # Gazebo Harmonic runtime services, camera rendering and pose broadcasts.
    child(world, "plugin", name="gz::sim::systems::Physics", filename="gz-sim-physics-system")
    child(world, "plugin", name="gz::sim::systems::UserCommands", filename="gz-sim-user-commands-system")
    child(world, "plugin", name="gz::sim::systems::SceneBroadcaster", filename="gz-sim-scene-broadcaster-system")
    child(world, "plugin", name="gz::sim::systems::Sensors", filename="gz-sim-sensors-system")

    child(world, "gravity", "0 0 -9.8")
    scene = child(world, "scene")
    child(scene, "ambient", "0.7 0.7 0.7 1")
    child(scene, "background", "0.85 0.88 0.92 1")
    light = child(world, "light", type="directional", name="sun")
    child(light, "pose", "0 0 20 0 0 0")
    child(light, "diffuse", "0.8 0.8 0.8 1")
    child(light, "specular", "0.2 0.2 0.2 1")
    child(light, "direction", "-0.4 -0.4 -1")

    # Floor surface is exactly 50x50 m.
    box_model(world, "arena_floor", 0, 0, -0.05, WORLD_SIZE, WORLD_SIZE,
              0.10, (0.62, 0.66, 0.62))

    # Thin walls are inside the arena boundaries.
    edge = HALF_SIZE - WALL_THICKNESS / 2
    wall_z = WALL_HEIGHT / 2
    box_model(world, "wall_north", 0, edge, wall_z,
              WORLD_SIZE, WALL_THICKNESS, WALL_HEIGHT, (0.5, 0.5, 0.55))
    box_model(world, "wall_south", 0, -edge, wall_z,
              WORLD_SIZE, WALL_THICKNESS, WALL_HEIGHT, (0.5, 0.5, 0.55))
    box_model(world, "wall_east", edge, 0, wall_z,
              WALL_THICKNESS, WORLD_SIZE, WALL_HEIGHT, (0.5, 0.5, 0.55))
    box_model(world, "wall_west", -edge, 0, wall_z,
              WALL_THICKNESS, WORLD_SIZE, WALL_HEIGHT, (0.5, 0.5, 0.55))

    for landmark in landmarks:
        cylinder_model(world, landmark)

    ET.indent(sdf, space="  ")
    WORLD_PATH.parent.mkdir(parents=True, exist_ok=True)
    ET.ElementTree(sdf).write(WORLD_PATH, encoding="utf-8", xml_declaration=True)


def generate_map(landmarks):
    pixels = int(round(WORLD_SIZE / MAP_RESOLUTION))
    if not math.isclose(pixels * MAP_RESOLUTION, WORLD_SIZE):
        raise ValueError("WORLD_SIZE must be divisible by MAP_RESOLUTION")

    # ROS map conventions: 254=free; 0=occupied; first file row is north (+Y).
    mapdata = bytearray([254]) * (pixels * pixels)

    def draw_disk(x, y, radius):
        cx = (x + HALF_SIZE) / MAP_RESOLUTION
        cy = (HALF_SIZE - y) / MAP_RESOLUTION
        rp = radius / MAP_RESOLUTION
        col_min = max(0, int(math.floor(cx - rp)))
        col_max = min(pixels - 1, int(math.ceil(cx + rp)))
        row_min = max(0, int(math.floor(cy - rp)))
        row_max = min(pixels - 1, int(math.ceil(cy + rp)))
        radius_sq = radius * radius
        for row in range(row_min, row_max + 1):
            yy = HALF_SIZE - (row + 0.5) * MAP_RESOLUTION
            for col in range(col_min, col_max + 1):
                xx = -HALF_SIZE + (col + 0.5) * MAP_RESOLUTION
                if (xx - x) ** 2 + (yy - y) ** 2 <= radius_sq:
                    mapdata[row * pixels + col] = 0

    for landmark in landmarks:
        draw_disk(landmark["x"], landmark["y"],
                  CYLINDER_RADIUS + MAP_INFLATION_RADIUS)

    # Draw border walls matching the SDF wall positions.
    border = max(1, int(math.ceil(WALL_THICKNESS / MAP_RESOLUTION)))
    for row in range(pixels):
        base = row * pixels
        if row < border or row >= pixels - border:
            mapdata[base:base + pixels] = b"\x00" * pixels
        else:
            mapdata[base:base + border] = b"\x00" * border
            mapdata[base + pixels - border:base + pixels] = b"\x00" * border

    MAPS_DIR.mkdir(parents=True, exist_ok=True)
    with PGM_PATH.open("wb") as f:
        f.write(f"P5\n{pixels} {pixels}\n255\n".encode("ascii"))
        f.write(mapdata)

    YAML_PATH.write_text(
        f"image: {PGM_PATH.name}\n"
        f"resolution: {MAP_RESOLUTION}\n"
        f"origin: [{-HALF_SIZE:.3f}, {-HALF_SIZE:.3f}, 0.0]\n"
        "negate: 0\noccupied_thresh: 0.65\nfree_thresh: 0.196\nmode: trinary\n",
        encoding="utf-8"
    )
    return pixels


def main():
    landmarks = generate_landmarks()
    # JSON includes conventional landmark list and consistent world metadata.
    payload = {
        "world_name": WORLD_NAME,
        "world_size_m": WORLD_SIZE,
        "map_resolution": MAP_RESOLUTION,
        "origin": [-HALF_SIZE, -HALF_SIZE, 0.0],
        "landmarks": landmarks,
    }
    MAPS_DIR.mkdir(parents=True, exist_ok=True)
    JSON_PATH.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    generate_world(landmarks)
    pixels = generate_map(landmarks)
    print(f"Generated {WORLD_NAME}: {WORLD_SIZE:g} m x {WORLD_SIZE:g} m")
    print(f"Cylinder landmarks: {len(landmarks)}")
    print(f"Occupancy map: {pixels} x {pixels} pixels ({MAP_RESOLUTION} m/pixel)")
    for path in (WORLD_PATH, JSON_PATH, PGM_PATH, YAML_PATH):
        print(f"  {path}")
    print("Note: check map filename and landmark JSON fields in existing launch/localization nodes.")


if __name__ == "__main__":
    main()
