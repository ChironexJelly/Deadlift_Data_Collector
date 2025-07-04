import uuid
from datetime import datetime

def generate_uuid():
    return str(uuid.uuid4())[:8]

def generate_human_session_id(name: str) -> str:
    """
    Generate a human-friendly session ID like:
    prashant_2025-07-01_abc12345
    """
    name = name.lower().replace(" ", "_")
    date = datetime.now().strftime("%Y-%m-%d")
    uid = generate_uuid()
    return f"{name}_{date}_{uid}"
