import cv2
import mediapipe as mp
import numpy as np
import socket
import json
import time
import math
import queue  # Import queue for internal use

# --- MediaPipe Setup ---
mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles


class DataStreamer:
    """
    Manages MediaPipe pose estimation, calculates derived metrics (angles, velocity, reps),
    and streams the data over a TCP socket.
    """

    def __init__(self, receiver_ip, port, deadlift_bottom_threshold=0.8):
        self.receiver_ip = receiver_ip
        self.port = port
        self.deadlift_bottom_threshold = deadlift_bottom_threshold  # Y-coordinate threshold for rep detection

        self.sender_socket = None
        self.pose_model = None  # MediaPipe pose object

        # --- Internal state for physics calculations and rep counting ---
        self._prev_landmarks_2d = None  # Stores 2D landmarks from the previous frame for velocity calc
        self._prev_time = None  # Stores timestamp of the previous frame
        self._rep_counter = 0  # Counts repetitions
        self._rep_state = 'TOP'  # State machine for rep detection (e.g., 'TOP', 'DOWN', 'BOTTOM', 'UP')

        # Queue to buffer processed data packets before sending.
        # This decouples processing from sending, preventing UI freezes.
        self.frame_data_queue = queue.Queue(maxsize=10)  # Max 10 packets in queue. Oldest will be dropped if full.

    def connect(self):
        """
        Establishes the TCP connection and initializes the MediaPipe pose model.
        Returns True on success, False on failure.
        """
        try:
            self.sender_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            self.sender_socket.connect((self.receiver_ip, self.port))
            print(f"[DataStreamer] Connected to receiver at {self.receiver_ip}:{self.port}")

            self.pose_model = mp_pose.Pose(
                min_detection_confidence=0.7,
                min_tracking_confidence=0.7
            )
            # Reset internal state upon successful connection for a clean session
            self._prev_landmarks_2d = None
            self._prev_time = None
            self._rep_counter = 0
            self._rep_state = 'TOP'
            return True
        except ConnectionRefusedError:
            print(
                f"[DataStreamer ERROR] Connection refused. Is receiver running on {self.receiver_ip}:{self.port} and firewall configured?")
            self.close()  # Clean up resources
            return False
        except Exception as e:
            print(f"[DataStreamer ERROR] An unexpected error occurred during connection: {e}")
            self.close()  # Clean up resources
            return False

    def close(self):
        """
        Closes the network socket and releases MediaPipe resources.
        """
        if self.sender_socket:
            self.sender_socket.close()
            self.sender_socket = None
            print("[DataStreamer] Socket closed.")
        if self.pose_model:
            self.pose_model.close()
            self.pose_model = None
            print("[DataStreamer] Pose model closed.")

    # --- Helper methods (internal to the class, prefixed with underscore) ---
    def _calculate_angle(self, a, b, c):
        """Calculates the angle between three 2D points (landmarks)."""
        a = np.array(a)
        b = np.array(b)
        c = np.array(c)
        radians = np.arctan2(c[1] - b[1], c[0] - b[0]) - \
                  np.arctan2(a[1] - b[1], a[0] - b[0])
        angle = np.abs(np.degrees(radians))
        if angle > 180.0:
            angle = 360 - angle
        return angle

    def _calculate_velocity(self, current_landmark_2d, prev_landmark_2d, time_diff):
        """Calculates 2D velocity of a landmark between frames."""
        if prev_landmark_2d is None or time_diff == 0:
            return 0.0
        current_pos = np.array(current_landmark_2d)
        prev_pos = np.array(prev_landmark_2d)
        distance = np.linalg.norm(current_pos - prev_pos)  # Euclidean distance
        velocity = distance / time_diff
        return float(velocity)

    def _update_deadlift_rep_counter(self, current_hip_y):
        """
        Updates the deadlift repetition counter based on hip Y-position.
        This is a simple state machine; may need calibration.
        """
        is_at_bottom = current_hip_y > self.deadlift_bottom_threshold

        if self._rep_state == 'TOP' and is_at_bottom:
            self._rep_state = 'DOWN'
        elif self._rep_state == 'DOWN' and not is_at_bottom:
            # Hip moving up from bottom, signify transition
            self._rep_state = 'BOTTOM'
        elif self._rep_state == 'BOTTOM' and not is_at_bottom:
            # Hip well above bottom, moving towards top
            self._rep_state = 'UP'
        elif self._rep_state == 'UP' and current_hip_y < (
                self.deadlift_bottom_threshold - 0.1):  # Ensure it passes through top
            self._rep_counter += 1
            self._rep_state = 'TOP'  # Ready for next rep
            print(f"[DataStreamer] Repetition: {self._rep_counter}")  # You might log this or pass it back to main

    def process_frame(self, frame_rgb, current_timestamp):
        """
        Processes a single RGB frame for pose estimation, calculates metrics,
        and prepares a data packet.

        Args:
            frame_rgb (numpy.ndarray): The current frame in RGB format.
            current_timestamp (float): Timestamp of the current frame (e.g., from time.time()).

        Returns:
            tuple: (annotated_frame_bgr, data_packet_dict)
                   - annotated_frame_bgr: The frame with MediaPipe landmarks drawn (BGR format).
                   - data_packet_dict: A dictionary containing all pose, angle, and physics data.
                                       Returns None for both if processing fails or no pose detected.
        """
        if not self.pose_model:
            return None, None  # Pose model not initialized

        # MediaPipe requires immutable image for processing
        frame_rgb.flags.writeable = False
        results = self.pose_model.process(frame_rgb)

        # Make image writeable again for drawing annotations
        frame_rgb.flags.writeable = True
        annotated_frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)  # Convert back to BGR for OpenCV display

        angles_data = {}
        pose_data_raw = []
        physics_data = {}
        full_data_packet = None

        if results.pose_landmarks:
            # Draw landmarks on the frame
            mp_drawing.draw_landmarks(
                annotated_frame_bgr,
                results.pose_landmarks,
                mp_pose.POSE_CONNECTIONS,
                landmark_drawing_spec=mp_drawing_styles.get_default_pose_landmarks_style()
            )

            landmarks = results.pose_landmarks.landmark
            current_landmarks_2d = {}  # Store 2D coords for velocity calculation
            for i, landmark in enumerate(landmarks):
                # Raw pose data
                pose_data_raw.append({
                    'id': i,
                    'x': landmark.x,
                    'y': landmark.y,
                    'z': landmark.z,
                    'visibility': landmark.visibility
                })
                # Store 2D coordinates for velocity calculation
                landmark_name = mp_pose.PoseLandmark(i).name
                current_landmarks_2d[landmark_name] = [landmark.x, landmark.y]

            # --- Calculate Angles Data ---
            # Define landmark points (using normalized X, Y)
            shoulder_l = [landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER].x,
                          landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER].y]
            elbow_l = [landmarks[mp_pose.PoseLandmark.LEFT_ELBOW].x, landmarks[mp_pose.PoseLandmark.LEFT_ELBOW].y]
            wrist_l = [landmarks[mp_pose.PoseLandmark.LEFT_WRIST].x, landmarks[mp_pose.PoseLandmark.LEFT_WRIST].y]
            angles_data['left_elbow'] = round(self._calculate_angle(shoulder_l, elbow_l, wrist_l), 2)

            shoulder_r = [landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER].x,
                          landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER].y]
            elbow_r = [landmarks[mp_pose.PoseLandmark.RIGHT_ELBOW].x, landmarks[mp_pose.PoseLandmark.RIGHT_ELBOW].y]
            wrist_r = [landmarks[mp_pose.PoseLandmark.RIGHT_WRIST].x, landmarks[mp_pose.PoseLandmark.RIGHT_WRIST].y]
            angles_data['right_elbow'] = round(self._calculate_angle(shoulder_r, elbow_r, wrist_r), 2)

            hip_l = [landmarks[mp_pose.PoseLandmark.LEFT_HIP].x, landmarks[mp_pose.PoseLandmark.LEFT_HIP].y]
            knee_l = [landmarks[mp_pose.PoseLandmark.LEFT_KNEE].x, landmarks[mp_pose.PoseLandmark.LEFT_KNEE].y]
            ankle_l = [landmarks[mp_pose.PoseLandmark.LEFT_ANKLE].x, landmarks[mp_pose.PoseLandmark.LEFT_ANKLE].y]
            angles_data['left_knee'] = round(self._calculate_angle(hip_l, knee_l, ankle_l), 2)

            hip_r = [landmarks[mp_pose.PoseLandmark.RIGHT_HIP].x, landmarks[mp_pose.PoseLandmark.RIGHT_HIP].y]
            knee_r = [landmarks[mp_pose.PoseLandmark.RIGHT_KNEE].x, landmarks[mp_pose.PoseLandmark.RIGHT_KNEE].y]
            ankle_r = [landmarks[mp_pose.PoseLandmark.RIGHT_ANKLE].x, landmarks[mp_pose.PoseLandmark.RIGHT_ANKLE].y]
            angles_data['right_knee'] = round(self._calculate_angle(hip_r, knee_r, ankle_r), 2)

            # Hip angle (e.g., for deadlifts)
            if all(val is not None for val in [knee_l, hip_l, shoulder_l]):
                angles_data['left_hip'] = round(self._calculate_angle(knee_l, hip_l, shoulder_l), 2)
            if all(val is not None for val in [knee_r, hip_r, shoulder_r]):
                angles_data['right_hip'] = round(self._calculate_angle(knee_r, hip_r, shoulder_r), 2)

            # --- Calculate Physics Data ---
            time_diff = current_timestamp - self._prev_time if self._prev_time is not None else 0

            if self._prev_landmarks_2d:
                # Calculate velocities for key points
                physics_data['left_wrist_vel'] = self._calculate_velocity(
                    current_landmarks_2d.get(mp_pose.PoseLandmark.LEFT_WRIST.name),
                    self._prev_landmarks_2d.get(mp_pose.PoseLandmark.LEFT_WRIST.name),
                    time_diff
                )
                physics_data['right_wrist_vel'] = self._calculate_velocity(
                    current_landmarks_2d.get(mp_pose.PoseLandmark.RIGHT_WRIST.name),
                    self._prev_landmarks_2d.get(mp_pose.PoseLandmark.RIGHT_WRIST.name),
                    time_diff
                )
                physics_data['left_hip_vel'] = self._calculate_velocity(
                    current_landmarks_2d.get(mp_pose.PoseLandmark.LEFT_HIP.name),
                    self._prev_landmarks_2d.get(mp_pose.PoseLandmark.LEFT_HIP.name),
                    time_diff
                )
                physics_data['right_hip_vel'] = self._calculate_velocity(
                    current_landmarks_2d.get(mp_pose.PoseLandmark.RIGHT_HIP.name),
                    self._prev_landmarks_2d.get(mp_pose.PoseLandmark.RIGHT_HIP.name),
                    time_diff
                )
            else:  # First frame, velocities are zero
                physics_data['left_wrist_vel'] = 0.0
                physics_data['right_wrist_vel'] = 0.0
                physics_data['left_hip_vel'] = 0.0
                physics_data['right_hip_vel'] = 0.0

            # Update repetition counter (using left hip visibility as an indicator)
            if landmarks[mp_pose.PoseLandmark.LEFT_HIP].visibility > 0.5:
                self._update_deadlift_rep_counter(landmarks[mp_pose.PoseLandmark.LEFT_HIP].y)
            physics_data['reps'] = self._rep_counter

            # --- Package all data for streaming ---
            full_data_packet = {
                'timestamp': current_timestamp,
                'angles': angles_data,
                'pose': pose_data_raw,
                'physics': physics_data
            }

        # Store current landmarks and time for next frame's velocity calculation
        self._prev_landmarks_2d = current_landmarks_2d
        self._prev_time = current_timestamp

        return annotated_frame_bgr, full_data_packet

    def stream_data_thread_func(self, stop_event):
        """
        This function runs in a separate thread. It continuously pulls data packets
        from the internal queue and sends them over the network.
        """
        print("[DataStreamer Thread] Started data sending thread.")
        while not stop_event.is_set():
            try:
                # Get data packet from queue with a timeout.
                # If no data, it will loop and check stop_event again.
                data_packet = self.frame_data_queue.get(timeout=1)

                if data_packet is None:  # Sentinel value to signal thread to stop
                    print("[DataStreamer Thread] Received stop signal (None). Exiting.")
                    break

                if self.sender_socket:
                    message = json.dumps(data_packet)
                    # Send message followed by a newline as a delimiter
                    self.sender_socket.sendall(message.encode('utf-8') + b'\n')
                else:
                    print("[DataStreamer Thread] Warning: Socket not connected, data not sent.")

            except queue.Empty:
                # No data in queue, continue loop and check stop_event
                continue
            except BrokenPipeError:
                print(
                    "[DataStreamer Thread ERROR] Connection to receiver lost (Broken Pipe). Terminating streaming thread.")
                self.close()  # Ensure socket and pose model are closed
                stop_event.set()  # Signal main thread to also stop if this happens
                break
            except Exception as e:
                print(
                    f"[DataStreamer Thread ERROR] An error occurred while sending data: {e}. Terminating streaming thread.")
                self.close()  # Ensure socket and pose model are closed
                stop_event.set()  # Signal main thread to also stop if this happens
                break

        self.close()  # Ensure resources are closed when the thread finishes its loop
        print("[DataStreamer Thread] Terminated.")

# The `if __name__ == "__main__":` block is removed or commented out
# in data_stream_module.py to prevent it from running automatically when imported.
# It should only define the class and its methods.