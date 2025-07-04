import os

def generate_session_folder(base_dir="recordings", lifter_name="unknown", session_id=None):
    """
    Returns path like recordings/prashant_2025-07-01_abcd1234/
    """
    if session_id is None:
        session_id = "default"

    folder_name = f"{lifter_name}_{session_id}"
    session_path = os.path.join(base_dir, folder_name)

    os.makedirs(session_path, exist_ok=True)
    return session_path
