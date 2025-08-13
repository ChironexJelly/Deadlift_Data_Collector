import sys
import os
import pandas as pd
import numpy as np
import math
import matplotlib.pyplot as plt
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.backends.backend_qt5agg import NavigationToolbar2QT as NavigationToolbar
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QPushButton, QLabel, QLineEdit, QFileDialog, QMessageBox, QSizePolicy,
    QScrollArea, QCheckBox, QGroupBox, QTextEdit, QSpacerItem,
    QDialog, QComboBox, QInputDialog, QSlider, QFrame
)
from PyQt5.QtCore import Qt
from matplotlib.ticker import MultipleLocator
from datetime import datetime
from scipy.signal import find_peaks

# Assume MediaPipe is available for landmark names, not for processing here.
try:
    import mediapipe as mp

    mp_pose_landmarks_enum = mp.solutions.pose.PoseLandmark
    mp_pose_landmarks_names = [lm.name for lm in mp_pose_landmarks_enum]
except ImportError:
    print("Warning: MediaPipe not found. Assuming standard landmark naming conventions.")
    mp_pose_landmarks_names = [
        'NOSE', 'LEFT_EYE_INNER', 'LEFT_EYE', 'LEFT_EYE_OUTER', 'RIGHT_EYE_INNER',
        'RIGHT_EYE', 'RIGHT_EYE_OUTER', 'MOUTH_LEFT', 'MOUTH_RIGHT', 'LEFT_EAR',
        'RIGHT_EAR', 'LEFT_SHOULDER', 'RIGHT_SHOULDER', 'LEFT_ELBOW', 'RIGHT_ELBOW',
        'LEFT_WRIST', 'RIGHT_WRIST', 'LEFT_PINKY', 'RIGHT_PINKY', 'LEFT_INDEX',
        'RIGHT_INDEX', 'LEFT_THUMB', 'RIGHT_THUMB', 'LEFT_HIP', 'RIGHT_HIP',
        'LEFT_KNEE', 'RIGHT_KNEE', 'LEFT_ANKLE', 'RIGHT_ANKLE', 'LEFT_HEEL',
        'RIGHT_HEEL', 'LEFT_FOOT_INDEX', 'RIGHT_FOOT_INDEX'
    ]


# --- Helper Function for 3D Angle Calculation ---
def calculate_angle_3d(p1, p2, p3):
    """
    Calculate the angle in degrees between three 3D points (landmarks).
    p1, p2, p3 are lists/tuples like [x, y, z].
    p2 is the vertex of the angle.
    Returns NaN if inputs are invalid or calculation fails.
    """
    if not all(isinstance(p, (tuple, list)) and len(p) == 3 for p in [p1, p2, p3]):
        return np.nan

    try:
        # Convert to numpy arrays for vector operations
        v1 = np.array(p1) - np.array(p2)
        v2 = np.array(p3) - np.array(p2)

        dot_product = np.dot(v1, v2)
        magnitude_v1 = np.linalg.norm(v1)
        magnitude_v2 = np.linalg.norm(v2)

        if magnitude_v1 == 0 or magnitude_v2 == 0:
            return np.nan  # Avoid division by zero

        cosine_angle = dot_product / (magnitude_v1 * magnitude_v2)
        cosine_angle = np.clip(cosine_angle, -1.0, 1.0)  # Clip value for numerical stability

        angle_radians = np.arccos(cosine_angle)
        return np.degrees(angle_radians)
    except Exception:
        return np.nan


# --- Helper to safely get landmark coordinates (now 3D) ---
def get_lm_coords_safe(df_row, landmark_name):
    x_col = f'{landmark_name}_X'
    y_col = f'{landmark_name}_Y'
    z_col = f'{landmark_name}_Z'  # Get Z coordinate

    if x_col in df_row and y_col in df_row and z_col in df_row:
        if pd.notna(df_row[x_col]) and pd.notna(df_row[y_col]) and pd.notna(df_row[z_col]):
            return [df_row[x_col], df_row[y_col], df_row[z_col]]  # Return 3D point
    return None


# --- Main Kinematics Processing Function ---
def process_kinematics_data(df_raw_landmarks):
    """
    Calculates various kinematic metrics from raw MediaPipe landmark data.
    """
    df = df_raw_landmarks.copy()  # Work on a copy

    # Ensure Timestamp is numeric
    if 'Timestamp' in df.columns:
        df['Timestamp'] = pd.to_numeric(df['Timestamp'], errors='coerce')
    else:
        # If no timestamp, create a dummy one based on frame number
        df['Timestamp'] = df.index / 30.0  # Assuming 30 FPS if not provided

    # Ensure all landmark coordinates are numeric
    for lm_name in mp_pose_landmarks_names:
        for coord in ['X', 'Y', 'Z', 'Visibility']:
            col = f'{lm_name}_{coord}'
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors='coerce')

    # --- Apply Smoothing to Raw Landmark Coordinates ---
    # This helps reduce jitter from MediaPipe detections
    smoothing_window = 5  # Adjust as needed
    for lm_name in mp_pose_landmarks_names:
        for coord in ['X', 'Y', 'Z']:
            col = f'{lm_name}_{coord}'
            if col in df.columns:
                # Apply rolling mean, handling NaNs
                df[col] = df[col].rolling(window=smoothing_window, min_periods=1, center=True).mean()

    # Drop rows where essential landmarks for basic calculations are missing (e.g., for bar position)
    df.dropna(subset=['RIGHT_WRIST_X', 'RIGHT_WRIST_Y', 'LEFT_WRIST_X', 'LEFT_WRIST_Y'], inplace=True)
    df.reset_index(drop=True, inplace=True)

    if df.empty:
        return pd.DataFrame()  # Return empty if no valid data remains

    # --- Calculate Joint Angles (now using 3D) ---
    angle_definitions = {
        'R_Hip': ('RIGHT_SHOULDER', 'RIGHT_HIP', 'RIGHT_KNEE'),
        'R_Knee': ('RIGHT_HIP', 'RIGHT_KNEE', 'RIGHT_ANKLE'),
        'R_Ankle': ('RIGHT_KNEE', 'RIGHT_ANKLE', 'RIGHT_HEEL'),
        'L_Hip': ('LEFT_SHOULDER', 'LEFT_HIP', 'LEFT_KNEE'),
        'L_Knee': ('LEFT_HIP', 'LEFT_KNEE', 'LEFT_ANKLE'),
        'L_Ankle': ('LEFT_KNEE', 'LEFT_ANKLE', 'LEFT_HEEL'),
        'R_Elbow': ('RIGHT_SHOULDER', 'RIGHT_ELBOW', 'RIGHT_WRIST'),
        'L_Elbow': ('LEFT_SHOULDER', 'LEFT_ELBOW', 'LEFT_WRIST'),
        'R_Shoulder': ('RIGHT_HIP', 'RIGHT_SHOULDER', 'RIGHT_ELBOW'),
        'L_Shoulder': ('LEFT_HIP', 'LEFT_SHOULDER', 'LEFT_ELBOW'),
    }

    for angle_name, (p1_name, p2_name, p3_name) in angle_definitions.items():
        df[angle_name] = df.apply(
            lambda row: calculate_angle_3d(  # Use 3D angle calculation
                get_lm_coords_safe(row, p1_name),
                get_lm_coords_safe(row, p2_name),
                get_lm_coords_safe(row, p3_name)
            ), axis=1
        )

    # Torso Angle (angle between vertical and line from hip to shoulder)
    df['Torso'] = np.nan
    for i, row in df.iterrows():
        r_hip = get_lm_coords_safe(row, 'RIGHT_HIP')
        l_hip = get_lm_coords_safe(row, 'LEFT_HIP')
        r_shoulder = get_lm_coords_safe(row, 'RIGHT_SHOULDER')
        l_shoulder = get_lm_coords_safe(row, 'LEFT_SHOULDER')

        if all(p is not None for p in [r_hip, l_hip, r_shoulder, l_shoulder]):
            # Use 3D midpoints
            mid_hip = [(r_hip[0] + l_hip[0]) / 2, (r_hip[1] + l_hip[1]) / 2, (r_hip[2] + l_hip[2]) / 2]
            mid_shoulder = [(r_shoulder[0] + l_shoulder[0]) / 2, (r_shoulder[1] + l_shoulder[1]) / 2,
                            (r_shoulder[2] + l_shoulder[2]) / 2]

            # Vertical reference point (a point directly above the mid_hip in 3D space)
            # Assuming Z-axis is depth, Y-axis is vertical.
            vertical_ref = [mid_hip[0], mid_hip[1] - 0.1, mid_hip[2]]  # Move slightly up in Y for vertical vector
            df.loc[i, 'Torso'] = calculate_angle_3d(vertical_ref, mid_hip, mid_shoulder)
        else:
            df.loc[i, 'Torso'] = np.nan

    # --- Calculate Barbell Metrics (Mid-Wrist) ---
    df['Bar_X'] = (df['RIGHT_WRIST_X'] + df['LEFT_WRIST_X']) / 2
    df['Bar_Y'] = (df['RIGHT_WRIST_Y'] + df['LEFT_WRIST_Y']) / 2
    df['Bar_Z'] = (df['RIGHT_WRIST_Z'] + df['LEFT_WRIST_Z']) / 2  # Add Bar_Z

    # Calculate time difference between frames
    df['dt'] = df['Timestamp'].diff().fillna(df['Timestamp'].diff().mean())
    df['dt'] = df['dt'].replace(0, np.nan)  # Avoid division by zero if timestamps are identical
    df['dt'].fillna(df['dt'].mean(), inplace=True)  # Fill any remaining NaNs with mean dt

    # --- Calculate Velocity (now 3D) ---
    df['Bar_Vel_X'] = df['Bar_X'].diff() / df['dt']
    df['Bar_Vel_Y'] = df['Bar_Y'].diff() / df['dt']
    df['Bar_Vel_Z'] = df['Bar_Z'].diff() / df['dt']  # Add Bar_Vel_Z

    # Apply rolling mean for smoothing velocities
    df['Bar_Vel_X'] = df['Bar_Vel_X'].rolling(window=smoothing_window, min_periods=1, center=True).mean()
    df['Bar_Vel_Y'] = df['Bar_Vel_Y'].rolling(window=smoothing_window, min_periods=1, center=True).mean()
    df['Bar_Vel_Z'] = df['Bar_Vel_Z'].rolling(window=smoothing_window, min_periods=1,
                                              center=True).mean()  # Smooth Z velocity

    # --- Calculate Acceleration (now 3D) ---
    df['Bar_Acc_X'] = df['Bar_Vel_X'].diff() / df['dt']
    df['Bar_Acc_Y'] = df['Bar_Vel_Y'].diff() / df['dt']
    df['Bar_Acc_Z'] = df['Bar_Vel_Z'].diff() / df['dt']  # Add Bar_Acc_Z

    # Apply rolling mean for smoothing accelerations
    df['Bar_Acc_X'] = df['Bar_Acc_X'].rolling(window=smoothing_window, min_periods=1, center=True).mean()
    df['Bar_Acc_Y'] = df['Bar_Acc_Y'].rolling(window=smoothing_window, min_periods=1, center=True).mean()
    df['Bar_Acc_Z'] = df['Bar_Acc_Z'].rolling(window=smoothing_window, min_periods=1,
                                              center=True).mean()  # Smooth Z acceleration

    return df


# --- Generic Rep Counting Logic ---
def count_reps_generic(df_kinematics, joint_to_track, params):
    """
    Detects reps based on angle thresholds and state machine for a specified joint.
    Assumes angle decreases during the 'down' phase and increases during the 'up' phase.
    Returns total reps and a list of rep details.
    """
    reps = 0
    # State: 0=START (at top), 1=DESCENT, 2=BOTTOM, 3=ASCENT, 4=COMPLETED
    rep_state = 0

    rep_details = []
    current_rep_start_frame = None
    current_rep_bottom_angle = 180  # Initialize with high value
    current_rep_bottom_frame = None
    rep_start_time = None

    # Tunable parameters
    top_angle = params['top_angle']
    bottom_angle = params['bottom_angle']
    completion_angle = params['completion_angle']
    min_angle_range = params['min_angle_range']

    for i, row in df_kinematics.iterrows():
        angle = row.get(joint_to_track, np.nan)
        current_time = row['Timestamp']

        if pd.isna(angle):
            continue

        if rep_state == 0:  # START state, waiting for descent (standing upright)
            if angle > top_angle:
                pass
            elif angle < top_angle - 5:  # Small drop to initiate descent
                rep_state = 1
                current_rep_start_frame = i
                rep_start_time = current_time
                current_rep_bottom_angle = 180
                current_rep_bottom_frame = None

        elif rep_state == 1:  # DESCENT state
            if angle < current_rep_bottom_angle:
                current_rep_bottom_angle = angle
                current_rep_bottom_frame = i

            if angle < bottom_angle:  # Reached bottom threshold
                rep_state = 2  # Transition to BOTTOM

        elif rep_state == 2:  # BOTTOM state, starting ascent
            if angle > bottom_angle + 5:  # Started ascending
                rep_state = 3  # Transition to ASCENT

        elif rep_state == 3:  # ASCENT state
            if angle > completion_angle:  # Reached completion threshold
                if current_rep_start_frame is not None and \
                        (df_kinematics.loc[current_rep_start_frame][
                             joint_to_track] - current_rep_bottom_angle) > min_angle_range:
                    reps += 1
                    rep_duration = current_time - rep_start_time if rep_start_time is not None else 0
                    rep_details.append({
                        'rep_num': reps,
                        'start_frame': current_rep_start_frame,
                        'bottom_frame': current_rep_bottom_frame,
                        'end_frame': i,
                        'peak_angle_at_start': df_kinematics.loc[current_rep_start_frame][joint_to_track],
                        'bottom_angle_in_rep': current_rep_bottom_angle,
                        'completion_angle': angle,
                        'duration': rep_duration
                    })

                rep_state = 4  # Transition to COMPLETED
                current_rep_start_frame = None
                current_rep_bottom_angle = 180
                current_rep_bottom_frame = None
                rep_start_time = None

        elif rep_state == 4:  # COMPLETED state, waiting for next descent
            if angle < top_angle - 5:  # Started new descent
                rep_state = 1
                current_rep_start_frame = i
                rep_start_time = current_time
                current_rep_bottom_angle = 180
                current_rep_bottom_frame = None
            elif angle > top_angle:  # Fully reset to standing
                rep_state = 0  # Back to START, ready for next rep

    return reps, rep_details


class FullSizePlotWindow(QDialog):
    def __init__(self, parent=None, df1_data=None, df2_data=None, available_metrics=None, initial_metric=None,
                 file1_name="File 1", file2_name="File 2"):
        super().__init__(parent)
        self.setWindowTitle("Full-Size Kinematics Plot with Drawing")
        self.setGeometry(150, 150, 1200, 800)  # Larger window for full-size analysis

        self.df1_data = df1_data
        self.df2_data = df2_data
        self.file1_name = file1_name
        self.file2_name = file2_name

        self.available_metrics = available_metrics if available_metrics is not None else []
        self.current_metric = initial_metric if initial_metric in self.available_metrics else (
            self.available_metrics[0] if self.available_metrics else None)

        self.drawing_mode = False
        self.current_drawing_tool = None  # 'highlight', 'text', 'pen'
        self.drawing_active = False
        self.start_draw_x = None
        self.start_draw_y = None
        self.current_temp_draw_object = None  # For the temporary drawn rectangle/line
        self.background = None  # For blitting

        self.annotations = []  # List to store permanent annotations: {'type': 'highlight'/'text'/'pen', 'data': {...}}
        self.pen_points = []  # Temporary storage for points during active pen drawing

        self.init_ui()
        self.update_plot()  # Initial plot

    def init_ui(self):
        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(10, 10, 10, 10)
        main_layout.setSpacing(10)

        # Controls Layout
        control_layout = QHBoxLayout()

        # Metric Selection
        control_layout.addWidget(QLabel("Select Metric:"))
        self.metric_combo = QComboBox()
        self.metric_combo.addItems(self.available_metrics)
        if self.current_metric:
            self.metric_combo.setCurrentText(self.current_metric)
        self.metric_combo.currentTextChanged.connect(self.on_metric_changed)
        control_layout.addWidget(self.metric_combo)

        control_layout.addSpacing(20)

        # Drawing Tools Group
        drawing_tools_group = QGroupBox("Drawing Tools")
        drawing_tools_layout = QHBoxLayout(drawing_tools_group)
        drawing_tools_layout.setContentsMargins(5, 5, 5, 5)
        drawing_tools_layout.setSpacing(5)

        self.toggle_drawing_mode_button = QPushButton("Toggle Drawing Mode (Off)")
        self.toggle_drawing_mode_button.setCheckable(True)
        self.toggle_drawing_mode_button.clicked.connect(self.toggle_drawing_mode)
        drawing_tools_layout.addWidget(self.toggle_drawing_mode_button)

        self.highlight_tool_button = QPushButton("Highlight Region")
        self.highlight_tool_button.setCheckable(True)
        self.highlight_tool_button.clicked.connect(lambda: self.set_drawing_tool('highlight'))
        self.highlight_tool_button.setEnabled(False)
        drawing_tools_layout.addWidget(self.highlight_tool_button)

        self.text_tool_button = QPushButton("Add Text")
        self.text_tool_button.setCheckable(True)
        self.text_tool_button.clicked.connect(lambda: self.set_drawing_tool('text'))
        self.text_tool_button.setEnabled(False)
        drawing_tools_layout.addWidget(self.text_tool_button)

        self.pen_tool_button = QPushButton("Pen Tool")
        self.pen_tool_button.setCheckable(True)
        self.pen_tool_button.clicked.connect(lambda: self.set_drawing_tool('pen'))
        self.pen_tool_button.setEnabled(False)
        drawing_tools_layout.addWidget(self.pen_tool_button)

        control_layout.addWidget(drawing_tools_group)
        control_layout.addStretch(1)  # Push drawing tools to the left

        # Annotation Management Buttons
        annotation_mgmt_group = QGroupBox("Manage Annotations")
        annotation_mgmt_layout = QHBoxLayout(annotation_mgmt_group)
        annotation_mgmt_layout.setContentsMargins(5, 5, 5, 5)
        annotation_mgmt_layout.setSpacing(5)

        self.undo_draw_button = QPushButton("Undo Last Draw")
        self.undo_draw_button.clicked.connect(self.undo_last_draw)
        self.undo_draw_button.setEnabled(False)
        annotation_mgmt_layout.addWidget(self.undo_draw_button)

        self.clear_all_draws_button = QPushButton("Clear All Draws")
        self.clear_all_draws_button.clicked.connect(self.clear_all_draws)
        self.clear_all_draws_button.setEnabled(False)
        annotation_mgmt_layout.addWidget(self.clear_all_draws_button)

        control_layout.addWidget(annotation_mgmt_group)
        main_layout.addLayout(control_layout)

        # File 2 Comparison Controls
        if self.df2_data is not None:
            file2_compare_group = QGroupBox(f"Compare with {self.file2_name}")
            file2_compare_layout = QHBoxLayout(file2_compare_group)
            file2_compare_layout.setContentsMargins(5, 5, 5, 5)
            file2_compare_layout.setSpacing(10)

            self.show_file2_checkbox = QCheckBox("Show File 2")
            self.show_file2_checkbox.setChecked(True)  # Default to showing
            self.show_file2_checkbox.stateChanged.connect(self.update_plot)
            file2_compare_layout.addWidget(self.show_file2_checkbox)

            file2_compare_layout.addWidget(QLabel("Opacity:"))
            self.file2_opacity_slider = QSlider(Qt.Horizontal)
            self.file2_opacity_slider.setMinimum(0)
            self.file2_opacity_slider.setMaximum(100)
            self.file2_opacity_slider.setValue(70)  # Default 70% opacity
            self.file2_opacity_slider.setTickPosition(QSlider.TicksBelow)
            self.file2_opacity_slider.setTickInterval(10)
            self.file2_opacity_slider.valueChanged.connect(self.update_plot)
            file2_compare_layout.addWidget(self.file2_opacity_slider)
            file2_compare_layout.addStretch(1)
            main_layout.addWidget(file2_compare_group)

        # Matplotlib Graph Area
        self.figure = plt.figure(figsize=(10, 6))
        self.ax = self.figure.add_subplot(111)
        self.canvas = FigureCanvas(self.figure)
        self.canvas.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        main_layout.addWidget(self.canvas, stretch=1)

        self.toolbar = NavigationToolbar(self.canvas, self)
        main_layout.addWidget(self.toolbar)

        # Connect mouse events
        self.canvas.mpl_connect('button_press_event', self.on_mouse_press)
        self.canvas.mpl_connect('motion_notify_event', self.on_mouse_motion)
        self.canvas.mpl_connect('button_release_event', self.on_mouse_release)

        self.update_drawing_button_states()

    def get_metric_ylabel(self, metric_name):
        # Define appropriate Y-axis labels for different metrics
        if 'Angle' in metric_name or metric_name in ['L_Knee', 'R_Knee', 'L_Hip', 'R_Hip', 'Torso', 'L_Ankle',
                                                     'R_Ankle', 'L_Elbow', 'R_Elbow', 'L_Shoulder', 'R_Shoulder']:
            return 'Angle (degrees)'
        elif '_X' in metric_name or '_Y' in metric_name or '_Z' in metric_name:
            return 'Position (normalized units)'
        elif 'Vel' in metric_name:
            return 'Velocity (normalized units/s)'
        elif 'Acc' in metric_name:
            return 'Acceleration (normalized units/s²)'
        return 'Value'  # Default

    def on_metric_changed(self, text):
        self.current_metric = text
        self.update_plot()

    def toggle_drawing_mode(self):
        self.drawing_mode = self.toggle_drawing_mode_button.isChecked()
        if self.drawing_mode:
            self.toggle_drawing_mode_button.setText("Toggle Drawing Mode (On)")
            self.toolbar.set_message("Drawing Mode Active. Select a tool.")
            self.set_drawing_tool(None)  # Deselect any tool initially
        else:
            self.toggle_drawing_mode_button.setText("Toggle Drawing Mode (Off)")
            self.toolbar.set_message("")
            self.set_drawing_tool(None)  # Deselect tool when mode is off
            self.drawing_active = False  # Ensure drawing is stopped
            if self.current_temp_draw_object:
                self.current_temp_draw_object.remove()
                self.current_temp_draw_object = None
            self.canvas.draw()  # Redraw to clear any temporary drawing
        self.update_drawing_button_states()

    def set_drawing_tool(self, tool_name):
        self.current_drawing_tool = tool_name
        self.highlight_tool_button.setChecked(tool_name == 'highlight')
        self.text_tool_button.setChecked(tool_name == 'text')
        self.pen_tool_button.setChecked(tool_name == 'pen')

        if self.drawing_mode:
            if tool_name == 'highlight':
                self.toolbar.set_message("Drawing Mode: Highlight Region. Click and drag.")
            elif tool_name == 'text':
                self.toolbar.set_message("Drawing Mode: Add Text. Click to place text.")
            elif tool_name == 'pen':
                self.toolbar.set_message("Drawing Mode: Pen Tool. Click and drag to draw.")
            else:
                self.toolbar.set_message("Drawing Mode Active. Select a tool.")
        self.update_drawing_button_states()

    def update_drawing_button_states(self):
        self.highlight_tool_button.setEnabled(self.drawing_mode)
        self.text_tool_button.setEnabled(self.drawing_mode)
        self.pen_tool_button.setEnabled(self.drawing_mode)
        self.undo_draw_button.setEnabled(len(self.annotations) > 0)
        self.clear_all_draws_button.setEnabled(len(self.annotations) > 0)

    def on_mouse_press(self, event):
        if not self.drawing_mode or not event.inaxes or event.button != 1:  # Left mouse button
            return

        self.drawing_active = True
        self.start_draw_x = event.xdata
        self.start_draw_y = event.ydata  # For text placement

        if self.current_drawing_tool == 'highlight':
            # Store background for blitting
            self.background = self.canvas.copy_from_bbox(self.ax.bbox)
            # Create a temporary rectangle for visual feedback during drag
            self.current_temp_draw_object = self.ax.axvspan(self.start_draw_x, self.start_draw_x,
                                                            color='cyan', alpha=0.3, animated=True)
            self.canvas.draw()

        elif self.current_drawing_tool == 'pen':
            self.pen_points = [(self.start_draw_x, self.start_draw_y)]
            # Store background for blitting
            self.background = self.canvas.copy_from_bbox(self.ax.bbox)
            # Create a temporary line for visual feedback during drag
            self.current_temp_draw_object, = self.ax.plot(self.start_draw_x, self.start_draw_y,
                                                          color='red', linewidth=2, animated=True)
            self.canvas.draw()

    def on_mouse_motion(self, event):
        if not self.drawing_active or not self.drawing_mode or not event.inaxes:
            return

        if self.current_drawing_tool == 'highlight' and self.current_temp_draw_object and self.background is not None:
            current_x = event.xdata
            if current_x is not None and self.start_draw_x is not None:
                min_x = min(self.start_draw_x, current_x)
                max_x = max(self.start_draw_x, current_x)

                y_min, y_max = self.ax.get_ylim()
                # Update the rectangle's coordinates
                self.current_temp_draw_object.set_xy([[min_x, y_min], [min_x, y_max], [max_x, y_max], [max_x, y_min]])

                self.canvas.restore_region(self.background)
                self.ax.draw_artist(self.current_temp_draw_object)
                self.canvas.blit(self.ax.bbox)
                self.canvas.flush_events()

        elif self.current_drawing_tool == 'pen' and self.current_temp_draw_object and self.background is not None:
            current_x = event.xdata
            current_y = event.ydata
            if current_x is not None and current_y is not None:
                self.pen_points.append((current_x, current_y))
                x_coords, y_coords = zip(*self.pen_points)
                self.current_temp_draw_object.set_data(x_coords, y_coords)

                self.canvas.restore_region(self.background)
                self.ax.draw_artist(self.current_temp_draw_object)
                self.canvas.blit(self.ax.bbox)
                self.canvas.flush_events()

    def on_mouse_release(self, event):
        if not self.drawing_active or not self.drawing_mode or not event.inaxes or event.button != 1:
            return

        self.drawing_active = False
        self.background = None  # Clear background

        # Remove temporary drawing object
        if self.current_temp_draw_object:
            self.current_temp_draw_object.remove()
            self.current_temp_draw_object = None

        if self.current_drawing_tool == 'highlight':
            end_draw_x = event.xdata
            if self.start_draw_x is not None and end_draw_x is not None:
                start_ts = min(self.start_draw_x, end_draw_x)
                end_ts = max(self.start_draw_x, end_draw_x)
                if abs(end_ts - start_ts) > 0.1:  # Minimum duration for a highlight
                    self.annotations.append({'type': 'highlight', 'data': {'start_ts': start_ts, 'end_ts': end_ts}})
                    QMessageBox.information(self, "Highlight Added",
                                            f"Highlighted region from {start_ts:.2f}s to {end_ts:.2f}s.")
                else:
                    QMessageBox.information(self, "Invalid Selection",
                                            "Please click and drag to select a duration for the highlight.")

        elif self.current_drawing_tool == 'text':
            x_pos = event.xdata
            y_pos = event.ydata
            if x_pos is not None and y_pos is not None:
                text, ok = QInputDialog.getText(self, "Add Text Annotation", "Enter text for annotation:")
                if ok and text:
                    self.annotations.append({'type': 'text', 'data': {'x': x_pos, 'y': y_pos, 'text': text}})
                    QMessageBox.information(self, "Text Added",
                                            f"Text annotation '{text}' added at ({x_pos:.2f}, {y_pos:.2f}).")
                elif not ok:
                    QMessageBox.information(self, "Cancelled", "Text annotation cancelled.")
                else:
                    QMessageBox.warning(self, "No Text", "Text annotation cannot be empty.")

        elif self.current_drawing_tool == 'pen':
            if len(self.pen_points) > 1:  # Only save if more than one point was drawn
                self.annotations.append({'type': 'pen', 'data': {'points': self.pen_points}})
                QMessageBox.information(self, "Drawing Added",
                                        f"Freehand drawing with {len(self.pen_points)} points added.")
            else:
                QMessageBox.information(self, "No Drawing", "No significant freehand drawing detected.")
            self.pen_points = []  # Clear temporary points

        self.start_draw_x = None
        self.start_draw_y = None
        self.update_drawing_button_states()
        self.update_plot()  # Redraw with new permanent annotations

    def undo_last_draw(self):
        if self.annotations:
            removed_annotation = self.annotations.pop()
            QMessageBox.information(self, "Undo Successful",
                                    f"Removed last annotation of type: {removed_annotation['type']}.")
            self.update_drawing_button_states()
            self.update_plot()
        else:
            QMessageBox.information(self, "No Annotations", "No annotations to undo.")

    def clear_all_draws(self):
        if QMessageBox.question(self, "Clear All", "Are you sure you want to clear all drawings?",
                                QMessageBox.Yes | QMessageBox.No) == QMessageBox.Yes:
            self.annotations = []
            QMessageBox.information(self, "Cleared", "All drawings cleared.")
            self.update_drawing_button_states()
            self.update_plot()

    def update_plot(self):
        self.ax.clear()  # Clear existing plot

        if self.df1_data is None or self.current_metric is None or self.current_metric not in self.df1_data.columns:
            self.ax.set_title("No data or metric selected for File 1.")
            self.ax.set_xticks([])
            self.ax.set_yticks([])
            self.canvas.draw()
            return

        # Plot File 1 data
        time_data1 = self.df1_data['Timestamp']
        value_data1 = self.df1_data[self.current_metric]
        self.ax.plot(time_data1, value_data1, color='blue', label=self.file1_name)

        # Plot File 2 data if available and enabled
        if self.df2_data is not None and self.show_file2_checkbox.isChecked() and self.current_metric in self.df2_data.columns:
            time_data2 = self.df2_data['Timestamp']
            value_data2 = self.df2_data[self.current_metric]
            opacity = self.file2_opacity_slider.value() / 100.0
            self.ax.plot(time_data2, value_data2, color='orange', alpha=opacity, label=self.file2_name)
            self.ax.legend()  # Show legend if both files are plotted

        self.ax.set_title(f"Full-Size Plot: {self.current_metric}")
        self.ax.set_xlabel('Time (seconds)')
        self.ax.set_ylabel(self.get_metric_ylabel(self.current_metric))
        self.ax.grid(True, which='both', linestyle='--', linewidth=0.5)
        self.ax.xaxis.set_major_locator(MultipleLocator(5))
        self.ax.xaxis.set_minor_locator(MultipleLocator(1))
        self.ax.autoscale(enable=True, axis='x', tight=True)
        self.ax.autoscale(enable=True, axis='y', tight=True)
        if 'Angle' in self.get_metric_ylabel(self.current_metric):
            self.ax.yaxis.set_major_locator(MultipleLocator(10))
            self.ax.yaxis.set_minor_locator(MultipleLocator(5))

        # Redraw all permanent annotations
        for annotation in self.annotations:
            if annotation['type'] == 'highlight':
                data = annotation['data']
                self.ax.axvspan(data['start_ts'], data['end_ts'], color='purple', alpha=0.2)
            elif annotation['type'] == 'text':
                data = annotation['data']
                self.ax.text(data['x'], data['y'], data['text'],
                             color='red', fontsize=10, ha='center', va='bottom',
                             bbox=dict(facecolor='white', alpha=0.7, edgecolor='none', boxstyle='round,pad=0.2'))
            elif annotation['type'] == 'pen':
                data = annotation['data']
                x_coords, y_coords = zip(*data['points'])
                self.ax.plot(x_coords, y_coords, color='red', linewidth=2)

        self.figure.tight_layout()
        self.canvas.draw()


class KinematicsAnalyzerApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Kinematics Analyzer & Comparer")
        self.setGeometry(100, 100, 1400, 900)  # Wider window for side-by-side comparison

        self.df1 = None
        self.df2 = None
        self.file1_path = None
        self.file2_path = None
        self.rep_details1 = []  # Store auto-detected rep details for file 1
        self.rep_details2 = []  # Store auto-detected rep details for file 2

        # Manual Labeling Variables (for main window's rep highlighting)
        self.manual_labeling_mode = False
        self.drawing_active = False
        self.start_draw_x = None
        self.current_draw_rect = None  # For the temporary drawn rectangle
        self.manual_reps_data = []  # List of {'start_ts': ..., 'end_ts': ..., 'rep_num': ...}
        self.background = None  # For blitting in manual drawing

        # List of all possible metrics that can be plotted
        self.available_metrics = [
            'L_Knee', 'L_Hip', 'L_Ankle', 'L_Elbow', 'L_Shoulder',
            'R_Knee', 'R_Hip', 'R_Ankle', 'R_Elbow', 'R_Shoulder',
            'Torso', 'Bar_X', 'Bar_Y', 'Bar_Z',
            'Bar_Vel_X', 'Bar_Vel_Y', 'Bar_Vel_Z',
            'Bar_Acc_X', 'Bar_Acc_Y', 'Bar_Acc_Z'
        ]
        self.metric_checkboxes = {}  # To store QCheckBox widgets

        self.init_ui()

    def init_ui(self):
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QVBoxLayout(central_widget)

        main_layout.setContentsMargins(10, 10, 10, 10)
        main_layout.setSpacing(10)

        # --- File Load Section ---
        file_load_group = QGroupBox("Load Data Files")
        file_load_group.setStyleSheet("QGroupBox { font-weight: bold; }")
        file_load_layout = QVBoxLayout(file_load_group)

        # File 1
        h_layout1 = QHBoxLayout()
        self.load_file1_button = QPushButton("Load File 1")
        self.load_file1_button.clicked.connect(lambda: self.load_csv_file(1))
        self.file1_path_label = QLabel("No file 1 loaded.")
        h_layout1.addWidget(self.load_file1_button)
        h_layout1.addWidget(self.file1_path_label)
        h_layout1.addStretch(1)  # Push widgets to the left
        file_load_layout.addLayout(h_layout1)

        # File 2
        h_layout2 = QHBoxLayout()
        self.load_file2_button = QPushButton("Load File 2")
        self.load_file2_button.clicked.connect(lambda: self.load_csv_file(2))
        self.file2_path_label = QLabel("No file 2 loaded.")
        h_layout2.addWidget(self.load_file2_button)
        h_layout2.addWidget(self.file2_path_label)
        h_layout2.addStretch(1)  # Push widgets to the left
        file_load_layout.addLayout(h_layout2)
        main_layout.addWidget(file_load_group)

        # --- Control Buttons ---
        control_layout = QHBoxLayout()
        self.clear_all_button = QPushButton("Clear All Data")
        self.clear_all_button.clicked.connect(self.clear_all_data)
        control_layout.addWidget(self.clear_all_button)

        self.generate_plots_button = QPushButton("Generate Plots")
        self.generate_plots_button.clicked.connect(self.update_graph)
        self.generate_plots_button.setEnabled(False)  # Disable until a file is loaded
        control_layout.addWidget(self.generate_plots_button)

        self.save_analysis_button = QPushButton("Save Analysis")
        self.save_analysis_button.clicked.connect(self.save_analysis)
        self.save_analysis_button.setEnabled(False)  # Disable until data is loaded
        control_layout.addWidget(self.save_analysis_button)

        # New button for full-size plot
        self.open_full_size_plot_button = QPushButton("Open Full-Size Plot")
        self.open_full_size_plot_button.clicked.connect(self.open_full_size_plot)
        self.open_full_size_plot_button.setEnabled(False)  # Enabled only if File 1 is loaded
        control_layout.addWidget(self.open_full_size_plot_button)

        control_layout.addStretch(1)  # Push buttons to the left
        main_layout.addLayout(control_layout)

        # --- Metric Selection Area ---
        metrics_group = QGroupBox("Select Metrics to Plot (Main View)")
        metrics_group.setStyleSheet("QGroupBox { font-weight: bold; }")
        metrics_scroll_area = QScrollArea()
        metrics_scroll_area.setWidgetResizable(True)
        metrics_content_widget = QWidget()
        metrics_layout = QHBoxLayout(metrics_content_widget)  # Use QHBoxLayout for horizontal flow
        metrics_layout.setContentsMargins(5, 5, 5, 5)
        metrics_layout.setSpacing(10)

        # Create checkboxes for all available metrics
        for i, metric in enumerate(self.available_metrics):
            checkbox = QCheckBox(metric)
            checkbox.setChecked(False)  # Default to unchecked
            # Automatically check some common ones for convenience
            if metric in ['L_Knee', 'L_Hip', 'Torso', 'Bar_Y', 'Bar_Vel_Y']:
                checkbox.setChecked(True)
            self.metric_checkboxes[metric] = checkbox
            metrics_layout.addWidget(checkbox)

        metrics_layout.addStretch(1)  # Push checkboxes to the left

        metrics_scroll_area.setWidget(metrics_content_widget)
        metrics_group_layout = QVBoxLayout(metrics_group)
        metrics_group_layout.addWidget(metrics_scroll_area)
        main_layout.addWidget(metrics_group)

        # --- Peak/Valley Highlighting Option ---
        highlight_layout = QHBoxLayout()
        self.highlight_peaks_checkbox = QCheckBox("Highlight Peaks & Valleys")
        self.highlight_peaks_checkbox.setChecked(True)  # Default to checked
        highlight_layout.addWidget(self.highlight_peaks_checkbox)
        highlight_layout.addStretch(1)  # Push checkbox to the left

        # New widget for Peak/Valley Legend
        self.peak_valley_legend_text = QTextEdit()
        self.peak_valley_legend_text.setReadOnly(True)
        self.peak_valley_legend_text.setMaximumHeight(40)  # Keep it compact
        self.peak_valley_legend_text.setMinimumHeight(40)
        self.peak_valley_legend_text.setStyleSheet(
            "font-size: 10px; border: 1px solid gray; padding: 2px; background-color: #f0f0f0;")
        self.peak_valley_legend_text.setText("Peaks: ● (Red) | Valleys: ● (Green)")
        highlight_layout.addWidget(self.peak_valley_legend_text)

        main_layout.addLayout(highlight_layout)

        # --- Rep Detection Settings ---
        rep_detection_group = QGroupBox("Rep Detection Settings (for File 1 primary plot)")
        rep_detection_group.setStyleSheet("QGroupBox { font-weight: bold; }")
        rep_detection_layout = QHBoxLayout(rep_detection_group)
        rep_detection_layout.setContentsMargins(5, 5, 5, 5)
        rep_detection_layout.setSpacing(10)

        rep_detection_layout.addWidget(QLabel("Joint:"))
        self.rep_joint_input = QLineEdit("L_Knee")  # Default to L_Knee for squat-like motions
        self.rep_joint_input.setFixedWidth(80)  # Fixed width for input
        rep_detection_layout.addWidget(self.rep_joint_input)

        rep_detection_layout.addWidget(QLabel("Top Angle:"))
        self.rep_top_angle_input = QLineEdit("160")
        self.rep_top_angle_input.setFixedWidth(60)
        rep_detection_layout.addWidget(self.rep_top_angle_input)

        rep_detection_layout.addWidget(QLabel("Bottom Angle:"))
        self.rep_bottom_angle_input = QLineEdit("80")
        self.rep_bottom_angle_input.setFixedWidth(60)
        rep_detection_layout.addWidget(self.rep_bottom_angle_input)

        rep_detection_layout.addWidget(QLabel("Completion Angle:"))
        self.rep_completion_angle_input = QLineEdit("140")
        self.rep_completion_angle_input.setFixedWidth(60)
        rep_detection_layout.addWidget(self.rep_completion_angle_input)

        rep_detection_layout.addWidget(QLabel("Min ROM:"))
        self.rep_min_rom_input = QLineEdit("20")
        self.rep_min_rom_input.setFixedWidth(60)
        rep_detection_layout.addWidget(self.rep_min_rom_input)

        self.detect_reps_button = QPushButton("Detect Reps")
        self.detect_reps_button.clicked.connect(self.run_rep_detection)
        self.detect_reps_button.setEnabled(False)  # Enable only when File 1 is loaded
        rep_detection_layout.addWidget(self.detect_reps_button)

        self.detected_reps_label = QLabel("Detected Reps: 0 (File 1)")
        self.detected_reps_label.setAlignment(Qt.AlignCenter)
        self.detected_reps_label.setStyleSheet("font-size: 14px; font-weight: bold; color: #333;")
        rep_detection_layout.addWidget(self.detected_reps_label)
        rep_detection_layout.addStretch(1)  # Push widgets to the left
        main_layout.addWidget(rep_detection_group)

        # --- Manual Rep Labeling Section ---
        manual_label_group = QGroupBox("Manual Rep Labeling (for File 1 primary plot)")
        manual_label_group.setStyleSheet("QGroupBox { font-weight: bold; }")
        manual_label_layout = QHBoxLayout(manual_label_group)
        manual_label_layout.setContentsMargins(5, 5, 5, 5)
        manual_label_layout.setSpacing(10)

        self.enable_manual_label_button = QPushButton("Enable Manual Labeling")
        self.enable_manual_label_button.setCheckable(True)  # Make it toggleable
        self.enable_manual_label_button.clicked.connect(self.toggle_manual_labeling_mode)
        manual_label_layout.addWidget(self.enable_manual_label_button)

        self.undo_manual_label_button = QPushButton("Undo Last Manual Label")
        self.undo_manual_label_button.clicked.connect(self.undo_last_manual_label)
        manual_label_layout.addWidget(self.undo_manual_label_button)

        self.clear_manual_labels_button = QPushButton("Clear All Manual Labels")
        self.clear_manual_labels_button.clicked.connect(self.clear_manual_labels)
        manual_label_layout.addWidget(self.clear_manual_labels_button)

        self.manual_label_status_label = QLabel("Mode: Off")
        self.manual_label_status_label.setAlignment(Qt.AlignCenter)
        self.manual_label_status_label.setStyleSheet("font-size: 12px; font-weight: bold; color: gray;")
        manual_label_layout.addWidget(self.manual_label_status_label)
        manual_label_layout.addStretch(1)  # Push widgets to the left
        main_layout.addWidget(manual_label_group)

        # --- Matplotlib Graph Area ---
        # Initialize figure and canvas without subplots yet
        self.figure = plt.figure(figsize=(12, 8))  # Default size
        self.canvas = FigureCanvas(self.figure)
        self.canvas.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        main_layout.addWidget(self.canvas, stretch=1)

        # Add the navigation toolbar. This toolbar inherently supports mouse scroll for zoom.
        self.toolbar = NavigationToolbar(self.canvas, self)
        main_layout.addWidget(self.toolbar)

        # Connect mouse events for manual labeling (in main window)
        self.canvas.mpl_connect('button_press_event', self.on_mouse_press)
        self.canvas.mpl_connect('motion_notify_event', self.on_mouse_motion)
        self.canvas.mpl_connect('button_release_event', self.on_mouse_release)

        # Initial plot to show empty state
        self.clear_all_axes()
        self.update_control_buttons()

    def plot_peaks_valleys(self, ax, time_data, value_data, metric_name, color='black'):
        """
        Detects and plots local peaks (maxima) and valleys (minima) on the given axes.
        """
        # Remove NaNs before peak detection to avoid errors
        non_nan_indices = ~np.isnan(value_data)
        time_data_clean = time_data[non_nan_indices]
        value_data_clean = value_data[non_nan_indices]

        if len(value_data_clean) < 2:
            return  # Not enough data for peaks

        # Heuristic for peak/valley detection parameters
        data_range = np.max(value_data_clean) - np.min(value_data_clean)

        distance_param = max(15, len(value_data_clean) // 50)  # At least 15 frames, or 1/50th of total length
        prominence_param = data_range * 0.05  # 5% of the data range for significance

        # Detect peaks (local maxima)
        peaks, _ = find_peaks(value_data_clean, distance=distance_param, prominence=prominence_param)
        ax.plot(time_data_clean[peaks], value_data_clean[peaks], "o", color='red', markersize=6)

        # Detect valleys (local minima) by finding peaks in the inverted signal
        valleys, _ = find_peaks(-value_data_clean, distance=distance_param, prominence=prominence_param)
        ax.plot(time_data_clean[valleys], value_data_clean[valleys], "o", color='green', markersize=6)

    def load_csv_file(self, file_num):
        file_dialog = QFileDialog()
        file_path, _ = file_dialog.getOpenFileName(self, f"Select Full Data CSV File {file_num}", "",
                                                   "CSV Files (*_full_data.csv);;All Files (*)")

        if file_path:
            try:
                df_raw = pd.read_csv(file_path).copy()
                df_raw.columns = df_raw.columns.str.strip()

                # Process kinematics
                df_processed = process_kinematics_data(df_raw)

                if df_processed.empty:
                    QMessageBox.warning(self, "Empty Data",
                                        f"No valid kinematic data found in {os.path.basename(file_path)} after processing. Check CSV content.")
                    return

                if file_num == 1:
                    self.df1 = df_processed
                    self.file1_path = file_path
                    self.file1_path_label.setText(os.path.basename(file_path))
                    self.rep_details1 = []  # Reset auto-detected rep details for new file
                    self.manual_reps_data = []  # Reset manual reps for new file
                    # Initialize rep columns
                    self.df1['rep_label'] = 0
                    self.df1['rep_id'] = 0
                    self.df1['rep_phase'] = 'rest'
                else:
                    self.df2 = df_processed
                    self.file2_path = file_path
                    self.file2_path_label.setText(os.path.basename(file_path))
                    self.rep_details2 = []  # Reset auto-detected rep details for new file
                    # Initialize rep columns for df2 as well, though rep detection is only for df1 currently
                    self.df2['rep_label'] = 0
                    self.df2['rep_id'] = 0
                    self.df2['rep_phase'] = 'rest'

                QMessageBox.information(self, "Load Successful", f"File {file_num} loaded and processed successfully.")
                self.update_control_buttons()
                self.update_graph()  # Auto-update graph after loading
            except Exception as e:
                QMessageBox.critical(self, "Error", f"Failed to load or process CSV {file_num}: {e}")
                if file_num == 1:
                    self.df1 = None
                    self.file1_path = None
                    self.file1_path_label.setText("Error loading file 1.")
                    self.rep_details1 = []
                    self.manual_reps_data = []
                else:
                    self.df2 = None
                    self.file2_path = None
                    self.file2_path_label.setText("Error loading file 2.")
                    self.rep_details2 = []
                self.update_control_buttons()

    def run_rep_detection(self):
        if self.df1 is None:
            QMessageBox.warning(self, "No Data", "Load File 1 to perform rep detection.")
            return

        try:
            rep_params = {
                'joint_to_track': self.rep_joint_input.text().strip(),
                'top_angle': float(self.rep_top_angle_input.text()),
                'bottom_angle': float(self.rep_bottom_angle_input.text()),
                'completion_angle': float(self.rep_completion_angle_input.text()),
                'min_angle_range': float(self.rep_min_rom_input.text())
            }
        except ValueError:
            QMessageBox.warning(self, "Invalid Input", "Please enter valid numbers for rep detection thresholds.")
            return

        # Validate joint_to_track exists in df1
        if rep_params['joint_to_track'] not in self.df1.columns:
            QMessageBox.warning(self, "Invalid Joint",
                                f"Joint '{rep_params['joint_to_track']}' not found in File 1 data. Please check spelling or select another joint.")
            return

        total_reps, rep_details = count_reps_generic(self.df1, rep_params['joint_to_track'], rep_params)
        self.rep_details1 = rep_details
        self.detected_reps_label.setText(f"Detected Reps: {total_reps} (File 1)")

        # Rep details are applied to df1 during save_analysis, or can be visualized here.
        self.update_graph()  # Redraw graph with new rep highlights

    def toggle_manual_labeling_mode(self):
        self.manual_labeling_mode = self.enable_manual_label_button.isChecked()
        if self.manual_labeling_mode:
            self.manual_label_status_label.setText("Mode: Active (Click & Drag)")
            self.manual_label_status_label.setStyleSheet("font-size: 12px; font-weight: bold; color: blue;")
            self.toolbar.set_message("Manual Labeling Mode: Click and drag on a plot to define a rep.")
        else:
            self.manual_label_status_label.setText("Mode: Off")
            self.manual_label_status_label.setStyleSheet("font-size: 12px; font-weight: bold; color: gray;")
            self.toolbar.set_message("")  # Clear toolbar message

        # Force redraw to ensure any visual changes (like toolbar message) are applied
        self.canvas.draw()

    def undo_last_manual_label(self):
        if self.manual_reps_data:
            last_rep = self.manual_reps_data.pop()
            QMessageBox.information(self, "Undo Successful", f"Removed Manually labeled Rep {last_rep['rep_num']}.")
            self.update_control_buttons()  # Update button state
            self.update_graph()  # Redraw to reflect the change
        else:
            QMessageBox.information(self, "No Labels to Undo", "There are no manual labels to undo.")

    def clear_manual_labels(self):
        self.manual_reps_data = []
        QMessageBox.information(self, "Manual Labels Cleared", "All manually labeled repetitions have been cleared.")
        self.update_control_buttons()  # Update button state
        self.update_graph()  # Redraw to remove highlights

    def on_mouse_press(self, event):
        if self.manual_labeling_mode and event.inaxes and event.button == 1:  # Left mouse button
            if self.df1 is None:
                QMessageBox.warning(self, "No Data", "Load File 1 to manually label reps.")
                self.toggle_manual_labeling_mode()  # Turn off mode
                self.enable_manual_label_button.setChecked(False)
                return

            self.drawing_active = True
            self.start_draw_x = event.xdata

            # Store the background of the specific axes being drawn on for blitting
            self.background = self.canvas.copy_from_bbox(event.inaxes.bbox)

            # Create a temporary rectangle for visual feedback during drag
            # Use axvspan for vertical span, which is common for rep highlighting
            self.current_draw_rect = event.inaxes.axvspan(self.start_draw_x, self.start_draw_x,
                                                          color='cyan', alpha=0.5, animated=True)
            self.canvas.draw()

    def on_mouse_motion(self, event):
        if self.drawing_active and event.inaxes and self.current_draw_rect and self.background is not None:
            current_x = event.xdata
            if current_x is not None and self.start_draw_x is not None:
                # Update the temporary rectangle's extent
                min_x = min(self.start_draw_x, current_x)
                max_x = max(self.start_draw_x, current_x)

                # Get current y-limits of the axes to ensure the span covers the full height
                y_min, y_max = event.inaxes.get_ylim()
                # Use set_xy to update the rectangle's coordinates
                self.current_draw_rect.set_xy([[min_x, y_min], [min_x, y_max], [max_x, y_max], [max_x, y_min]])

                self.canvas.restore_region(self.background)  # Restore background
                event.inaxes.draw_artist(self.current_draw_rect)  # Redraw only the rectangle
                self.canvas.blit(event.inaxes.bbox)  # Blit the updated area
                self.canvas.flush_events()

    def on_mouse_release(self, event):
        if self.drawing_active and event.inaxes and event.button == 1:  # Left mouse button release
            self.drawing_active = False
            self.background = None  # Clear background

            # Remove the temporary rectangle
            if self.current_draw_rect:
                self.current_draw_rect.remove()
                self.current_draw_rect = None

            end_draw_x = event.xdata
            if self.start_draw_x is not None and end_draw_x is not None:
                start_ts = min(self.start_draw_x, end_draw_x)
                end_ts = max(self.start_draw_x, end_draw_x)

                # Ensure valid range and not just a click
                if abs(end_ts - start_ts) > 0.1:  # Minimum duration for a rep (0.1 seconds)
                    new_rep_num = len(self.manual_reps_data) + 1
                    self.manual_reps_data.append({
                        'rep_num': new_rep_num,
                        'start_ts': start_ts,
                        'end_ts': end_ts
                    })
                    QMessageBox.information(self, "Rep Labeled",
                                            f"Manually labeled Rep {new_rep_num} from {start_ts:.2f}s to {end_ts:.2f}s.")
                else:
                    QMessageBox.information(self, "Invalid Selection",
                                            "Please click and drag to select a duration for the rep.")

            self.start_draw_x = None
            self.update_control_buttons()  # Update button state
            self.update_graph()  # Redraw to show permanent highlight

    def clear_all_data(self):
        self.df1 = None
        self.df2 = None
        self.file1_path = None
        self.file2_path = None
        self.rep_details1 = []  # Clear auto-detected rep details
        self.rep_details2 = []  # Clear auto-detected rep details
        self.manual_reps_data = []  # Clear manual rep details
        self.file1_path_label.setText("No file 1 loaded.")
        self.file2_path_label.setText("No file 2 loaded.")
        self.detected_reps_label.setText("Detected Reps: 0 (File 1)")  # Reset rep label
        self.manual_label_status_label.setText("Mode: Off")  # Reset manual label status
        self.enable_manual_label_button.setChecked(False)  # Uncheck button
        self.clear_all_axes()
        self.update_control_buttons()
        QMessageBox.information(self, "Cleared", "All loaded data has been cleared.")

    def update_control_buttons(self):
        is_data_loaded = self.df1 is not None or self.df2 is not None
        self.generate_plots_button.setEnabled(is_data_loaded)
        self.save_analysis_button.setEnabled(is_data_loaded)
        self.detect_reps_button.setEnabled(self.df1 is not None)  # Enable rep detection only if file 1 is loaded
        self.enable_manual_label_button.setEnabled(
            self.df1 is not None)  # Enable manual labeling only if file 1 is loaded
        self.undo_manual_label_button.setEnabled(
            self.df1 is not None and len(self.manual_reps_data) > 0)  # Enable undo only if labels exist
        self.clear_manual_labels_button.setEnabled(
            self.df1 is not None and len(self.manual_reps_data) > 0)  # Enable clear only if labels exist
        self.open_full_size_plot_button.setEnabled(
            self.df1 is not None)  # Enable full-size plot only if File 1 is loaded

    def update_graph(self):
        self.clear_all_axes()

        selected_metrics = [metric for metric, checkbox in self.metric_checkboxes.items() if checkbox.isChecked()]

        if not selected_metrics:
            self.ax_placeholder.set_title('Select metrics and load data to generate plots.')
            self.canvas.draw()
            return

        num_metrics = len(selected_metrics)
        num_cols = 2 if self.df1 is not None and self.df2 is not None else 1

        self.figure.clear()  # Clear existing figure

        if num_metrics == 0:  # Handle case where no metrics are selected, but data might be loaded
            self.ax_placeholder = self.figure.add_subplot(111)
            self.ax_placeholder.set_title('Select metrics to plot.')
            self.ax_placeholder.set_xticks([])
            self.ax_placeholder.set_yticks([])
            self.ax_placeholder.spines['top'].set_visible(False)
            self.ax_placeholder.spines['right'].set_visible(False)
            self.ax_placeholder.spines['bottom'].set_visible(False)
            self.ax_placeholder.spines['left'].set_visible(False)
            self.canvas.draw()
            return

        if num_cols == 1:
            self.axes = self.figure.subplots(num_metrics, 1, sharex=True, squeeze=False)
            self.axes = self.axes.flatten()
        else:
            gs = self.figure.add_gridspec(num_metrics, 2, wspace=0.1)
            self.axes = []
            for i in range(num_metrics):
                ax1 = self.figure.add_subplot(gs[i, 0])
                ax2 = self.figure.add_subplot(gs[i, 1], sharey=ax1)
                self.axes.extend([ax1, ax2])
                if i > 0:
                    ax2.tick_params(labelleft=False)
                    ax2.set_ylabel('')

        for i, metric in enumerate(selected_metrics):
            if num_cols == 1:
                ax = self.axes[i]
                if self.df1 is not None and metric in self.df1.columns:
                    ax.plot(self.df1['Timestamp'], self.df1[metric], color='blue')
                    if metric == self.rep_joint_input.text().strip() and self.rep_details1:
                        self.plot_rep_highlights(ax, self.df1, self.rep_details1, label_type='auto')
                    if self.manual_reps_data:
                        self.plot_rep_highlights(ax, self.df1, self.manual_reps_data, label_type='manual')
                    if self.highlight_peaks_checkbox.isChecked():
                        self.plot_peaks_valleys(ax, self.df1['Timestamp'], self.df1[metric], metric)

                elif self.df2 is not None and metric in self.df2.columns:
                    ax.plot(self.df2['Timestamp'], self.df2[metric], color='orange')
                    if self.highlight_peaks_checkbox.isChecked():
                        self.plot_peaks_valleys(ax, self.df2['Timestamp'], self.df2[metric], metric)

                ax.set_ylabel(self.get_metric_ylabel(metric))
                ax.set_title(metric)
                ax.grid(True, which='both', linestyle='--', linewidth=0.5)
                ax.xaxis.set_major_locator(MultipleLocator(5))
                ax.xaxis.set_minor_locator(MultipleLocator(1))
                ax.autoscale(enable=True, axis='x', tight=True)
                ax.autoscale(enable=True, axis='y', tight=True)
                if 'Angle' in self.get_metric_ylabel(metric):
                    ax.yaxis.set_major_locator(MultipleLocator(10))
                    ax.yaxis.set_minor_locator(MultipleLocator(5))

            else:  # num_cols == 2 (comparison mode)
                ax1 = self.axes[i * 2]
                ax2 = self.axes[i * 2 + 1]

                if self.df1 is not None and metric in self.df1.columns:
                    ax1.plot(self.df1['Timestamp'], self.df1[metric], color='blue')
                    if metric == self.rep_joint_input.text().strip() and self.rep_details1:
                        self.plot_rep_highlights(ax1, self.df1, self.rep_details1, label_type='auto')
                    if self.manual_reps_data:
                        self.plot_rep_highlights(ax1, self.df1, self.manual_reps_data, label_type='manual')
                    if self.highlight_peaks_checkbox.isChecked():
                        self.plot_peaks_valleys(ax1, self.df1['Timestamp'], self.df1[metric], metric)

                ax1.set_ylabel(self.get_metric_ylabel(metric))
                ax1.set_title(f"File 1: {metric}")
                ax1.grid(True, which='both', linestyle='--', linewidth=0.5)
                ax1.xaxis.set_major_locator(MultipleLocator(5))
                ax1.xaxis.set_minor_locator(MultipleLocator(1))
                ax1.autoscale(enable=True, axis='x', tight=True)
                ax1.autoscale(enable=True, axis='y', tight=True)
                if 'Angle' in self.get_metric_ylabel(metric):
                    ax1.yaxis.set_major_locator(MultipleLocator(10))
                    ax1.yaxis.set_minor_locator(MultipleLocator(5))

                if self.df2 is not None and metric in self.df2.columns:
                    ax2.plot(self.df2['Timestamp'], self.df2[metric], color='orange')
                    if self.highlight_peaks_checkbox.isChecked():
                        self.plot_peaks_valleys(ax2, self.df2['Timestamp'], self.df2[metric], metric)

                ax2.set_title(f"File 2: {metric}")
                ax2.grid(True, which='both', linestyle='--', linewidth=0.5)
                ax2.xaxis.set_major_locator(MultipleLocator(5))
                ax2.xaxis.set_minor_locator(MultipleLocator(1))
                ax2.autoscale(enable=True, axis='x', tight=True)
                ax2.autoscale(enable=True, axis='y', tight=True)
                if 'Angle' in self.get_metric_ylabel(metric):
                    ax2.yaxis.set_major_locator(MultipleLocator(10))
                    ax2.yaxis.set_minor_locator(MultipleLocator(5))

                if i > 0:
                    ax1.sharex(self.axes[0])
                    ax2.sharex(self.axes[1])

        if num_metrics > 0:
            if num_cols == 1:
                self.axes[-1].set_xlabel('Time (seconds)')
            else:
                self.axes[-2].set_xlabel('Time (seconds)')
                self.axes[-1].set_xlabel('Time (seconds)')

        self.figure.tight_layout(rect=[0, 0, 0.95, 0.96])
        self.canvas.draw()

    def plot_rep_highlights(self, ax, df_data, rep_details_list, label_type='auto'):
        """Helper to plot rep highlights and text on a given axis."""
        if not rep_details_list:
            return

        # Calculate text Y position dynamically based on subplot's current Y-limits
        y_min, y_max = ax.get_ylim()
        # Place labels at 90% of the way up the plot, ensuring they are always visible
        text_y_pos_fixed = y_min + (y_max - y_min) * 0.9

        for rep in rep_details_list:
            if label_type == 'auto':
                start_ts = df_data.loc[rep['start_frame'], 'Timestamp'] if rep['start_frame'] in df_data.index else None
                end_ts = df_data.loc[rep['end_frame'], 'Timestamp'] if rep['end_frame'] in df_data.index else None
                rep_num = int(rep["rep_num"])
                color = 'yellow'
                text_label = f'Rep {rep_num}'
            elif label_type == 'manual':
                start_ts = rep['start_ts']
                end_ts = rep['end_ts']
                rep_num = int(rep["rep_num"])
                color = 'purple'  # Different color for manual reps
                text_label = f'Manual Rep {rep_num}'

            if start_ts is not None and end_ts is not None:
                ax.axvspan(start_ts, end_ts, color=color, alpha=0.3,
                           label=text_label if rep_num == 1 else "")  # Only label first rep for legend
                # Use smaller font and rotation for text labels
                ax.text((start_ts + end_ts) / 2, text_y_pos_fixed, text_label,
                        rotation=90, va='top', ha='center', color='black', fontsize=7,  # Smaller font size
                        bbox=dict(facecolor='white', alpha=0.7, edgecolor='none', boxstyle='round,pad=0.2'))

    def clear_all_axes(self):
        self.figure.clear()
        # Create a single placeholder axis if no data is loaded or metrics selected
        self.ax_placeholder = self.figure.add_subplot(111)
        self.ax_placeholder.set_title('Load CSV files and select metrics to plot.')
        self.ax_placeholder.set_xticks([])
        self.ax_placeholder.set_yticks([])
        self.ax_placeholder.spines['top'].set_visible(False)
        self.ax_placeholder.spines['right'].set_visible(False)
        self.ax_placeholder.spines['bottom'].set_visible(False)
        self.ax_placeholder.spines['left'].set_visible(False)
        self.canvas.draw()

    def get_metric_ylabel(self, metric_name):
        # Define appropriate Y-axis labels for different metrics
        if 'Angle' in metric_name or metric_name in ['L_Knee', 'R_Knee', 'L_Hip', 'R_Hip', 'Torso', 'L_Ankle',
                                                     'R_Ankle', 'L_Elbow', 'R_Elbow', 'L_Shoulder', 'R_Shoulder']:
            return 'Angle (degrees)'
        elif '_X' in metric_name or '_Y' in metric_name or '_Z' in metric_name:  # Updated to include Z
            return 'Position (normalized units)'
        elif 'Vel' in metric_name:
            return 'Velocity (normalized units/s)'
        elif 'Acc' in metric_name:
            return 'Acceleration (normalized units/s²)'
        return 'Value'  # Default

    def save_analysis(self):
        if self.df1 is None and self.df2 is None:
            QMessageBox.warning(self, "No Data", "Load data first before saving analysis.")
            return

        file_dialog = QFileDialog()
        # Suggest a default filename based on loaded files
        default_filename = "kinematics_analysis"
        if self.file1_path:
            base_name = os.path.splitext(os.path.basename(self.file1_path))[0]
            # Remove common suffixes like '_full_data' if present
            if base_name.endswith('_full_data'):
                base_name = base_name[:-len('_full_data')]
            default_filename = base_name

            if self.file2_path:
                base_name2 = os.path.splitext(os.path.basename(self.file2_path))[0]
                if base_name2.endswith('_full_data'):
                    base_name2 = base_name2[:-len('_full_data')]
                default_filename += f"_vs_{base_name2}"

        # Add a suffix if reps are present
        if self.rep_details1 or self.manual_reps_data:
            default_filename += "_rep_labeled"

        save_path_base, _ = file_dialog.getSaveFileName(self, "Save Analysis Output", default_filename,
                                                        "CSV Files (*.csv);;PNG Image (*.png);;All Files (*)")

        if not save_path_base:
            return  # User cancelled

        try:
            # Save the current plot as displayed in the GUI
            plot_path = os.path.splitext(save_path_base)[0] + ".png"
            self.figure.savefig(plot_path, dpi=300, bbox_inches='tight')

            # Generate and save a textual summary
            summary_path = os.path.splitext(save_path_base)[0] + "_summary.txt"
            with open(summary_path, 'w') as f:
                f.write("--- Kinematics Analysis Summary ---\n\n")
                f.write(f"Analysis Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")

                selected_metrics = [metric for metric, checkbox in self.metric_checkboxes.items() if
                                    checkbox.isChecked()]
                f.write("--- Metrics Analyzed ---\n")
                if selected_metrics:
                    for metric in selected_metrics:
                        f.write(f"- {metric}\n")
                else:
                    f.write("No specific metrics were selected for plotting, but overall data is summarized.\n")
                f.write("\n")

                if self.df1 is not None:
                    f.write(f"--- File 1: {os.path.basename(self.file1_path or 'N/A')} ---\n")
                    f.write(f"Total Frames: {len(self.df1)}\n")
                    f.write(f"Duration: {self.df1['Timestamp'].max():.2f} seconds\n")
                    f.write("\nKey Statistics (Min/Max/ROM):\n")
                    for metric in selected_metrics:
                        if metric in self.df1.columns and not self.df1[metric].isnull().all():
                            min_val = self.df1[metric].min()
                            max_val = self.df1[metric].max()
                            rom_val = max_val - min_val
                            f.write(f"  {metric}: Min={min_val:.2f}, Max={max_val:.2f}, ROM={rom_val:.2f}\n")
                        else:
                            f.write(f"  {metric}: Data N/A\n")

                    # Add rep detection summary for File 1
                    if self.rep_details1:
                        f.write(
                            f"\nAuto-Detected Reps (Joint: {self.rep_joint_input.text().strip()}): {len(self.rep_details1)} reps detected.\n")
                        for rep in self.rep_details1:
                            f.write(
                                f"  Rep {rep['rep_num']}: Start Angle={rep['peak_angle_at_start']:.1f}°, Bottom Angle={rep['bottom_angle_in_rep']:.1f}°, Completion Angle={rep['completion_angle']:.1f}°, Duration={rep['duration']:.2f}s\n")
                    else:
                        f.write("\nNo auto-detected reps for File 1 with current settings.\n")

                    if self.manual_reps_data:
                        f.write(f"\nManually Labeled Reps: {len(self.manual_reps_data)} reps.\n")
                        for rep in self.manual_reps_data:
                            f.write(
                                f"  Manual Rep {rep['rep_num']}: Start Time={rep['start_ts']:.2f}s, End Time={rep['end_ts']:.2f}s, Duration={(rep['end_ts'] - rep['start_ts']):.2f}s\n")
                    else:
                        f.write("\nNo manually labeled reps for File 1.\n")
                    f.write("\n")

                if self.df2 is not None:
                    f.write(f"--- File 2: {os.path.basename(self.file2_path or 'N/A')} ---\n")
                    f.write(f"Total Frames: {len(self.df2)}\n")
                    f.write(f"Duration: {self.df2['Timestamp'].max():.2f} seconds\n")
                    f.write("\nKey Statistics (Min/Max/ROM):\n")
                    for metric in selected_metrics:
                        if metric in self.df2.columns and not self.df2[metric].isnull().all():
                            min_val = self.df2[metric].min()
                            max_val = self.df2[metric].max()
                            rom_val = max_val - min_val
                            f.write(f"  {metric}: Min={min_val:.2f}, Max={max_val:.2f}, ROM={rom_val:.2f}\n")
                        else:
                            f.write(f"  {metric}: Data N/A\n")
                    f.write("\n")

                f.write("\n--- Notes ---\n")
                f.write(
                    "1. All positions, velocities, and accelerations are in normalized units (relative to image dimensions).\n")
                f.write("2. Angles are in degrees.\n")
                f.write("3. Bar position is the midpoint of the wrists.\n")
                f.write(
                    "4. For real-world units, a reference object of known size in the video is required for scaling.\n")

            # Save the full processed data to CSV, integrating both auto and manual reps
            if self.df1 is not None:
                # Create a copy of df1 to modify for saving
                df_to_save = self.df1.copy()

                # Reset rep columns to ensure clean application
                df_to_save['rep_label'] = 0
                df_to_save['rep_id'] = 0
                df_to_save['rep_phase'] = 'rest'

                # Apply auto-detected reps first
                if self.rep_details1:
                    for rep in self.rep_details1:
                        rep_num = rep['rep_num']
                        start_f = rep['start_frame']
                        bottom_f = rep['bottom_frame']
                        end_f = rep['end_frame']

                        start_f = max(0, start_f)
                        end_f = min(len(df_to_save) - 1, end_f)
                        bottom_f = min(len(df_to_save) - 1, bottom_f)

                        df_to_save.loc[start_f:end_f, 'rep_label'] = 1
                        df_to_save.loc[start_f:end_f, 'rep_id'] = rep_num

                        if start_f <= bottom_f:
                            df_to_save.loc[start_f:bottom_f, 'rep_phase'] = 'down'
                        df_to_save.loc[bottom_f, 'rep_phase'] = 'bottom'
                        if bottom_f + 1 <= end_f:
                            df_to_save.loc[bottom_f + 1:end_f, 'rep_phase'] = 'up'

                # Apply manually labeled reps (these will overwrite auto-detected if they overlap)
                if self.manual_reps_data:
                    manual_rep_id_offset = 1000  # Start manual rep IDs from a higher number
                    for i, rep in enumerate(self.manual_reps_data):
                        start_ts = rep['start_ts']
                        end_ts = rep['end_ts']
                        manual_rep_id = manual_rep_id_offset + i + 1  # Unique ID for manual rep

                        # Find frames within the manual rep timestamp range
                        frames_in_rep = df_to_save[
                            (df_to_save['Timestamp'] >= start_ts) & (df_to_save['Timestamp'] <= end_ts)].index

                        if not frames_in_rep.empty:
                            df_to_save.loc[frames_in_rep, 'rep_label'] = 1
                            df_to_save.loc[frames_in_rep, 'rep_id'] = manual_rep_id
                            df_to_save.loc[frames_in_rep, 'rep_phase'] = 'manual'  # Assign a generic 'manual' phase

                # Define the comprehensive list of columns to always save
                all_relevant_kinematics = [
                    'Timestamp', 'rep_label', 'rep_id', 'rep_phase',
                    'R_Hip', 'R_Knee', 'R_Ankle', 'L_Hip', 'L_Knee', 'L_Ankle',
                    'R_Elbow', 'L_Elbow', 'R_Shoulder', 'L_Shoulder', 'Torso',
                    'Bar_X', 'Bar_Y', 'Bar_Z',
                    'Bar_Vel_X', 'Bar_Vel_Y', 'Bar_Vel_Z',
                    'Bar_Acc_X', 'Bar_Acc_Y', 'Bar_Acc_Z'
                ]

                # Filter for columns that actually exist in the DataFrame
                existing_cols_to_save = [col for col in all_relevant_kinematics if col in df_to_save.columns]

                csv_output_path = os.path.splitext(save_path_base)[0] + "_processed_data.csv"
                df_to_save[existing_cols_to_save].to_csv(csv_output_path, index=False)
                QMessageBox.information(self, "Save Successful",
                                        f"Analysis saved to:\n"
                                        f"- Plot: {os.path.basename(plot_path)}\n"
                                        f"- Summary: {os.path.basename(summary_path)}\n"
                                        f"- Processed Data CSV: {os.path.basename(csv_output_path)}")
            else:
                QMessageBox.information(self, "Save Successful",
                                        f"Analysis saved to:\n"
                                        f"- Plot: {os.path.basename(plot_path)}\n"
                                        f"- Summary: {os.path.basename(summary_path)}")


        except Exception as e:
            QMessageBox.critical(self, "Error", f"Failed to save analysis: {e}")
            import traceback
            traceback.print_exc()

    def open_full_size_plot(self):
        if self.df1 is None:
            QMessageBox.warning(self, "No Data", "Please load File 1 to open the full-size plot for analysis.")
            return

        # Pass the df1 data and available metrics to the new window
        # Use a default metric if none are selected or if the default isn't available
        initial_metric_for_full_plot = 'L_Knee'
        selected_metrics = [metric for metric, checkbox in self.metric_checkboxes.items() if checkbox.isChecked()]
        if selected_metrics:
            initial_metric_for_full_plot = selected_metrics[0]  # Use the first selected metric as initial

        file1_name = os.path.basename(self.file1_path) if self.file1_path else "File 1"
        file2_name = os.path.basename(self.file2_path) if self.file2_path else "File 2"

        self.full_size_plot_window = FullSizePlotWindow(
            self,
            df1_data=self.df1,
            df2_data=self.df2,  # Pass df2 data
            available_metrics=self.available_metrics,
            initial_metric=initial_metric_for_full_plot,
            file1_name=file1_name,
            file2_name=file2_name
        )
        self.full_size_plot_window.exec_()  # Show as a modal dialog


if __name__ == '__main__':
    try:
        app = QApplication(sys.argv)
        window = KinematicsAnalyzerApp()
        window.show()
        sys.exit(app.exec_())
    except Exception as e:
        print(f"\nAn error occurred during GUI application startup or execution: {e}")
        import traceback

        traceback.print_exc()
        sys.exit(1)
