def get_position(x_center: float, image_width: int) -> str:
    """Return left / ahead / right based on the horizontal centre of a box."""
    ratio = x_center / image_width
    if ratio < 1 / 3:
        return "left"
    if ratio > 2 / 3:
        return "right"
    return "ahead"


def get_nearness(box_area: float, image_area: float) -> str:
    """Rough guess: a bigger box means the object is closer."""
    share = box_area / image_area
    if share > 0.25:
        return "very close"
    if share > 0.08:
        return "close"
    return "far"


def describe(name: str, box_xyxy, image_width: int, image_height: int) -> str:
    x1, y1, x2, y2 = box_xyxy
    position = get_position((x1 + x2) / 2, image_width)
    nearness = get_nearness((x2 - x1) * (y2 - y1), image_width * image_height)
    return f"{name} {position}, {nearness}"