

import time
from collections import deque

# Line crossing configuration
# LINE_Y_POSITION = 420  # Y-coordinate of horizontal line (center of 640px frame)
LINE_COLOR_DEFAULT = (0, 255, 0)  # Green
LINE_COLOR_CROSSED = (0, 0, 255)  # Red
# LINE_THICKNESS = 3
LINE_ALERT_DURATION = 2.0  # Seconds to keep line red after crossing


class LineCrossingDetector:
    
    def __init__(self, line_y, frame_width=640):
        self.line_y = line_y
        self.frame_width = frame_width
        self.track_positions = {}  # {track_id: deque of (x, y) positions}
        self.crossed_tracks = set()  # Track IDs that have crossed
        self.last_crossing_time = 0
        self.position_history_size = 10
        
    def update(self, track_id, center_x, center_y):

        # Initialize tracking for new ID
        if track_id not in self.track_positions:
            self.track_positions[track_id] = deque(maxlen=self.position_history_size)
        
        position_history = self.track_positions[track_id]
        position_history.append((center_x, center_y))
        
        # Need at least 2 positions to detect crossing
        if len(position_history) < 2:
            return False
        
        # Check if already crossed
        if track_id in self.crossed_tracks:
            return False
        
        # Get previous and current positions
        prev_x, prev_y = position_history[-2]
        curr_x, curr_y = position_history[-1]
        
        # Detect crossing: previous position was above line, current is below line
        # AND moving downward (y increasing)
        crossed_line = prev_y < self.line_y and curr_y >= self.line_y
        moving_downward = curr_y > prev_y
        
        if crossed_line and moving_downward:
            self.crossed_tracks.add(track_id)
            self.last_crossing_time = time.time()
            return True
        
        return False
    
    def cleanup_old_tracks(self, active_track_ids):
        """Remove tracking data for objects no longer in frame"""
        all_track_ids = set(self.track_positions.keys())
        inactive_ids = all_track_ids - active_track_ids
        
        for track_id in inactive_ids:
            del self.track_positions[track_id]
            self.crossed_tracks.discard(track_id)
    
    def is_line_alert_active(self):
        """Check if line should be displayed in alert color"""
        return (time.time() - self.last_crossing_time) < LINE_ALERT_DURATION
    
    def get_line_color(self):
        """Get current line color based on alert state"""
        return LINE_COLOR_CROSSED if self.is_line_alert_active() else LINE_COLOR_DEFAULT

