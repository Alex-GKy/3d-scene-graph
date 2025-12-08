"""Extract oriented bounding boxes from labelled point cloud data."""

import pandas as pd
import numpy as np
from scipy.spatial import ConvexHull


def compute_oriented_bbox_2d(points_2d: np.ndarray) -> tuple:
    """
    Compute the minimum area oriented bounding box in 2D using rotating calipers.
    Returns the center, width, height, and rotation angle.
    """
    if len(points_2d) < 3:
        # Fall back to axis-aligned for too few points
        min_pt = points_2d.min(axis=0)
        max_pt = points_2d.max(axis=0)
        center = (min_pt + max_pt) / 2
        size = max_pt - min_pt
        return center, size[0], size[1], 0.0

    try:
        hull = ConvexHull(points_2d)
        hull_points = points_2d[hull.vertices]
    except Exception:
        # Fallback for degenerate cases
        min_pt = points_2d.min(axis=0)
        max_pt = points_2d.max(axis=0)
        center = (min_pt + max_pt) / 2
        size = max_pt - min_pt
        return center, size[0], size[1], 0.0

    min_area = float('inf')
    best_box = None

    n = len(hull_points)
    for i in range(n):
        # Edge vector
        edge = hull_points[(i + 1) % n] - hull_points[i]
        edge_len = np.linalg.norm(edge)
        if edge_len < 1e-10:
            continue

        # Normalize edge to get rotation angle
        edge_normalized = edge / edge_len
        angle = np.arctan2(edge_normalized[1], edge_normalized[0])

        # Rotation matrix to align edge with x-axis
        cos_a, sin_a = np.cos(-angle), np.sin(-angle)
        rotation = np.array([[cos_a, -sin_a], [sin_a, cos_a]])

        # Rotate all hull points
        rotated = hull_points @ rotation.T

        # Get axis-aligned bounding box in rotated space
        min_rot = rotated.min(axis=0)
        max_rot = rotated.max(axis=0)
        size = max_rot - min_rot
        area = size[0] * size[1]

        if area < min_area:
            min_area = area
            center_rot = (min_rot + max_rot) / 2
            # Rotate center back
            cos_a, sin_a = np.cos(angle), np.sin(angle)
            rotation_back = np.array([[cos_a, -sin_a], [sin_a, cos_a]])
            center = center_rot @ rotation_back.T
            best_box = (center, size[0], size[1], angle)

    return best_box if best_box else (points_2d.mean(axis=0), 0, 0, 0)


def get_8_corners(center_xy: np.ndarray, width: float, height: float,
                  angle: float, z_min: float, z_max: float) -> np.ndarray:
    """
    Generate 8 corner points of the oriented bounding box.

    Returns corners in order:
    - Bottom 4 corners (z_min): counter-clockwise from front-right
    - Top 4 corners (z_max): counter-clockwise from front-right
    """
    # Half dimensions
    hw, hh = width / 2, height / 2

    # Local corner positions (before rotation)
    local_corners = np.array([
        [hw, hh],    # front-right
        [-hw, hh],   # front-left
        [-hw, -hh],  # back-left
        [hw, -hh],   # back-right
    ])

    # Rotation matrix
    cos_a, sin_a = np.cos(angle), np.sin(angle)
    rotation = np.array([[cos_a, -sin_a], [sin_a, cos_a]])

    # Rotate and translate to world coordinates
    rotated_corners = local_corners @ rotation.T + center_xy

    # Create 8 corners with z coordinates
    corners_3d = np.zeros((8, 3))
    # Bottom 4 corners
    corners_3d[:4, :2] = rotated_corners
    corners_3d[:4, 2] = z_min
    # Top 4 corners
    corners_3d[4:, :2] = rotated_corners
    corners_3d[4:, 2] = z_max

    return corners_3d


def main():
    input_file = "demo_scene_c_labeled.csv"

    print(f"Reading point cloud from {input_file}...")
    df = pd.read_csv(input_file, sep=';')

    # Get unique object labels (excluding header)
    object_labels = df['object_label'].unique()
    object_labels = [l for l in object_labels if l != 'object_label']

    bounding_boxes = []

    for obj_label in sorted(object_labels):
        print(f"Processing {obj_label}...")
        mask = df['object_label'] == obj_label
        points = df.loc[mask, ['x', 'y', 'z']].values

        if len(points) < 3:
            print(f"  Skipping {obj_label}: insufficient points")
            continue

        # Get semantic label for this object
        semantic_label = df.loc[mask, 'semantic_label'].iloc[0]

        # Get z extents (constrained to actual data)
        z_min = points[:, 2].min()
        z_max = points[:, 2].max()

        # Compute oriented bounding box in xy plane
        points_2d = points[:, :2]
        center_xy, width, height, angle = compute_oriented_bbox_2d(points_2d)

        # Generate 8 corners
        corners = get_8_corners(center_xy, width, height, angle, z_min, z_max)

        bbox_data = {
            "object_label": obj_label,
            "semantic_label": semantic_label,
            "center": {
                "x": float(center_xy[0]),
                "y": float(center_xy[1]),
                "z": float((z_min + z_max) / 2)
            },
            "dimensions": {
                "width": float(width),
                "height": float(height),
                "depth": float(z_max - z_min)
            },
            "rotation_angle_rad": float(angle),
            "rotation_angle_deg": float(np.degrees(angle)),
            "corners": [
                {"x": float(c[0]), "y": float(c[1]), "z": float(c[2])}
                for c in corners
            ],
            "corner_order": [
                "bottom_front_right", "bottom_front_left",
                "bottom_back_left", "bottom_back_right",
                "top_front_right", "top_front_left",
                "top_back_left", "top_back_right"
            ],
            "point_count": int(mask.sum())
        }
        bounding_boxes.append(bbox_data)
        print(f"  Points: {bbox_data['point_count']}, "
              f"Size: {width:.2f} x {height:.2f} x {z_max-z_min:.2f}, "
              f"Rotation: {np.degrees(angle):.1f}°")

    # Save as CSV with one row per corner point (8 points per bounding box)
    csv_output = "DATA/bounding_boxes.csv"
    rows = []
    for bbox in bounding_boxes:
        for i, corner in enumerate(bbox["corners"]):
            rows.append({
                "x": corner["x"],
                "y": corner["y"],
                "z": corner["z"],
                "object_label": bbox["object_label"],
                "semantic_label": bbox["semantic_label"],
                "corner_index": i
            })

    pd.DataFrame(rows).to_csv(csv_output, index=False, sep=';')
    print(f"\nSaved {len(bounding_boxes)} bounding boxes ({len(rows)} corner points) to {csv_output}")


if __name__ == "__main__":
    main()