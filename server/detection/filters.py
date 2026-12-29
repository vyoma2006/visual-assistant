ALLOWED = {
    "person", "chair", "couch", "bed", "dining table", "toilet", "tv", "laptop",
    "bottle", "cup", "backpack", "bicycle", "car", "motorcycle", "bus", "truck",
    "traffic light", "stop sign", "bench", "dog", "cat", "refrigerator", "sink",
}

# Minimum confidence per class. Anything not listed uses DEFAULT_CONF.
CLASS_CONF = {"person": 0.45, "bed": 0.45, "bottle": 0.6, "backpack": 0.6}
DEFAULT_CONF = 0.55

def keep(name: str, conf: float) -> bool:
    return name in ALLOWED and conf >= CLASS_CONF.get(name, DEFAULT_CONF)