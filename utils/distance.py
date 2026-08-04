"""Monocular distance and forward-collision-warning calculations."""

from math import inf


DEFAULT_FOCAL_LENGTH_PX = 500.0

# Approximate physical dimensions used by the thesis prototype. Production
# deployments should replace these values with calibrated class statistics.
REFERENCE_HEIGHTS_M = {
    "bicycle": 1.70,
    "car": 1.50,
    "motorcycle": 1.20,
    "bus": 3.20,
    "truck": 3.50,
    "van": 2.10,
    "medium_truck": 3.00,
}

REFERENCE_WIDTHS_M = {
    "bicycle": 0.60,
    "car": 1.85,
    "motorcycle": 0.80,
    "bus": 2.50,
    "truck": 2.50,
    "van": 2.00,
    "medium_truck": 2.30,
}


def estimate_distance_m(pixel_size, object_class, focal_length_px=DEFAULT_FOCAL_LENGTH_PX,
                        reference_heights_m=None):
    """Estimate camera-to-object distance with the pinhole-camera equation."""
    if pixel_size <= 0:
        raise ValueError("pixel_size must be positive")
    heights = reference_heights_m or REFERENCE_HEIGHTS_M
    if object_class not in heights:
        raise KeyError(f"No reference height configured for class: {object_class}")
    return heights[object_class] * focal_length_px / float(pixel_size)


def estimate_speed_kmh(pixel_displacement, pixel_width, reference_width_m, fps,
                       frame_interval=5, perspective_scale=2.0):
    """Map tracked image displacement to approximate relative speed."""
    if pixel_width <= 0 or fps <= 0 or frame_interval <= 0:
        raise ValueError("pixel_width, fps, and frame_interval must be positive")
    meters_per_sample = pixel_displacement * reference_width_m / pixel_width * perspective_scale
    return meters_per_sample * fps / frame_interval * 3.6


def time_to_collision_s(distance_m, closing_speed_kmh):
    """Return time to collision; non-closing targets have infinite TTC."""
    if distance_m < 0:
        raise ValueError("distance_m cannot be negative")
    if closing_speed_kmh <= 0:
        return inf
    return distance_m / (closing_speed_kmh / 3.6)


def collision_risk(distance_m, closing_speed_kmh, braking_time_s=3.0):
    """Classify risk using the thesis three-second TTC threshold."""
    ttc = time_to_collision_s(distance_m, closing_speed_kmh)
    if ttc <= braking_time_s * 0.5:
        return "High risk", ttc
    if ttc <= braking_time_s:
        return "Low risk", ttc
    return "No risk", ttc


# Backward-compatible wrappers used by the visualization pipeline.
def detect_distance_car(h):
    return estimate_distance_m(h, "car")


def detect_distance_bicycle(h):
    return estimate_distance_m(h, "bicycle")


def detect_distance_motorcycle(h):
    return estimate_distance_m(h, "motorcycle")


def detect_distance_bus(h):
    return estimate_distance_m(h, "bus")


def detect_distance_truck(h):
    return estimate_distance_m(h, "truck")
