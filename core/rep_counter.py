import time

class RepCounter:
    def __init__(self, joint="right_knee", up_thresh=160, down_thresh=90, min_rom=30, output_folder=None):
        self.joint = joint
        self.up_thresh = up_thresh
        self.down_thresh = down_thresh
        self.min_rom = min_rom

        self.state = "waiting_down"
        self.reps = 0
        self.rep_durations = []

        self.output_folder = output_folder

        self.rep_start_time = None
        self.rep_min_angle = None
        self.rep_max_angle = None

    def update(self, angles):
        angle = angles.get(self.joint, None)
        if angle is None or not isinstance(angle, float):
            return self.reps

        print(f"[DEBUG] {self.joint} angle: {angle:.1f}, State: {self.state}")

        if self.state == "waiting_down":
            if angle < self.down_thresh:
                self.state = "waiting_up"
                self.rep_start_time = time.time()
                self.rep_min_angle = angle
                self.rep_max_angle = angle
                print(f"[INFO] Transition to 'waiting_up' at angle {angle:.1f}")

        elif self.state == "waiting_up":
            self.rep_min_angle = min(self.rep_min_angle, angle)
            self.rep_max_angle = max(self.rep_max_angle, angle)

            if angle > self.up_thresh:
                rom = self.rep_max_angle - self.rep_min_angle
                duration = time.time() - self.rep_start_time if self.rep_start_time else 0

                if rom >= self.min_rom:
                    self.reps += 1
                    self.rep_durations.append(duration)
                    print(f"✅ Rep counted: {self.reps} (ROM: {rom:.1f}, duration: {duration:.2f}s)")
                else:
                    print(f"⚠️ ROM too low. (ROM: {rom:.1f}, required: {self.min_rom})")

                # ✅ Critical: Reset to start next rep
                self.state = "waiting_down"
                self.rep_start_time = None
                self.rep_min_angle = None
                self.rep_max_angle = None
                print("[INFO] Reset state to 'waiting_down'")

        return self.reps
