def parse_obj(event_msg: str) -> float:
    """Extract objective value from a logged metric message."""
    return float(event_msg.split("=")[1].strip().split()[0])


def get_logged_objectives(events: list) -> list[float]:
    """Extract all logged objective values from events."""
    obj_evts = [m for _, m in events if m.startswith("Metric: Objective")]
    return [parse_obj(ev) for ev in obj_evts]
