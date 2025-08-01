import numpy as np
from scipy.signal import lfilter

class TwoPulseCanceller:
    def __init__(self):
        """
        Initializes the two-pulse canceller (initial state of the filter is set to zero)

        Args:
            dtype: The numpy data type for the input
        """
        self.previous_chirp_y = None
    
    def _process_one_chirp(self, current_chirp_y):
        """
        Applies z[m] = y[m] - y[m-1] two-pulse canceller for one chirp
          slice across all antennas. current_chirp_z is one chirp slice, containing
          this chirp from all antennas. This way chirps accross antennas arent mixed
          and processed separately, which is important due to minor variations between 
          antennas.
        """
        # Convert current_chirp_y to numpy array if it isn't already
        if not isinstance(current_chirp_y, np.ndarray):
            current_chirp_y = np.array(current_chirp_y, dtype=complex)
        
        # If it is the first chirp, return itself, otherwise return y[m] - y[m-1]
        if self.previous_chirp_y is None:
            current_chirp_z = current_chirp_y.copy()
        else:
            current_chirp_z = current_chirp_y - self.previous_chirp_y
        
        self.previous_chirp_y = current_chirp_y.copy()
        return current_chirp_z

    def process_frame(self, y, slow_time_axis=0):
        """
        Processes the full frame (y) by iterating over slices along slow time axis
        """
        # print(y.shape)

        # Get dims of array
        num_chirps = y.shape[0]
        num_antennas = y.shape[1]
        num_slices = y.shape[slow_time_axis]

        # Create z with dims from y and init with zeros
        z = np.zeros_like(y)

        # Iterate over slow-time axis and apply pulse canceller to each chirp
        for i in range(num_slices):
            # Extract the current chirp slice
            slicer = [slice(None)] * y.ndim
            slicer[slow_time_axis] = i
            current_chirp_y = y[tuple(slicer)]
            
            current_chirp_z = self._process_one_chirp(current_chirp_y)
            
            z[tuple(slicer)] = current_chirp_z
            
        return z

    def reset(self):
        """
        Resets the internal filter state to zeros
        """
        self.previous_chirp_y = None 


class ThreePulseCanceller:
    """
    Three-pulse MTI canceller by cascading two instances of the TwoPulseCanceller
    """
    def __init__(self):
        self.canceller1 = TwoPulseCanceller()
        self.canceller2 = TwoPulseCanceller()

    def process_frame(self, y, slow_time_axis=0):
        """
        Processes a single frame of data using the cascaded two-pulse cancellers
        """
        z_intermediate = self.canceller1.process_frame(y, slow_time_axis=slow_time_axis)
        z = self.canceller2.process_frame(z_intermediate, slow_time_axis=slow_time_axis)
        return z

    def reset(self):
        """
        Resets the internal filter states of both cancellers
        """
        self.canceller1.reset()
        self.canceller2.reset()