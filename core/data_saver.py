import os
import json
from datetime import datetime

class DataSaver:
    def __init__(self, session_folder):
        self.session_folder = session_folder
        self.joint_data = {}     # {camera_name: [{frame, angles}]}
        self.physics_data = {}   # {camera_name: [{frame, metrics}]}

    def append_joint_angles(self, cam_name, angles):
        if cam_name not in self.joint_data:
            self.joint_data[cam_name] = []
        self.joint_data[cam_name].append({
            "timestamp": datetime.now().isoformat(),
            "angles": angles
        })

    def append_physics_data(self, cam_name, physics_metrics):
        if not physics_metrics:
            return
        if cam_name not in self.physics_data:
            self.physics_data[cam_name] = []
        self.physics_data[cam_name].append({
            "timestamp": datetime.now().isoformat(),
            "metrics": physics_metrics
        })

    def save_all(self):
        for cam_name, data in self.joint_data.items():
            path = os.path.join(self.session_folder, f"{cam_name}_joint_angles.json")
            with open(path, "w") as f:
                json.dump(data, f, indent=2)

        for cam_name, data in self.physics_data.items():
            path = os.path.join(self.session_folder, f"{cam_name}_physics_data.json")
            with open(path, "w") as f:
                json.dump(data, f, indent=2)

        print("✅ All data saved.")
