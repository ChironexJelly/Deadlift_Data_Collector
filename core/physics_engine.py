import time

class PhysicsEngine:
    def __init__(self, user_height_m, bar_weight_kg):
        self.user_height_m = user_height_m
        self.bar_weight_kg = bar_weight_kg
        self.px_to_m = None
        self.bar_positions = []
        self.timestamps = []

        self.rep_metrics = []  # Stores physics info per rep

    def calibrate_scale(self, frame_height_px):
        self.px_to_m = self.user_height_m / frame_height_px
        print(f"[Physics] Calibrated scale: {self.px_to_m:.6f} m/px")

    def update_bar_position(self, bar_y_px):
        if self.px_to_m is None:
            raise ValueError("PhysicsEngine not calibrated. Call calibrate_scale() first.")

        now = time.time()
        self.bar_positions.append(bar_y_px)
        self.timestamps.append(now)

        # Limit buffer to last 5 positions
        if len(self.bar_positions) > 5:
            self.bar_positions.pop(0)
            self.timestamps.pop(0)

        if len(self.bar_positions) >= 2:
            y1, y2 = self.bar_positions[-2:]
            t1, t2 = self.timestamps[-2:]

            dy_px = y2 - y1
            dt = t2 - t1

            if dt == 0:
                return None

            dy_m = dy_px * self.px_to_m
            velocity = dy_m / dt
            work = self.bar_weight_kg * 9.81 * abs(dy_m)
            power = work / dt

            return {
                "bar_velocity_m_s": velocity,
                "bar_height_change_m": dy_m,
                "work_j": work,
                "power_w": power
            }

        return None
