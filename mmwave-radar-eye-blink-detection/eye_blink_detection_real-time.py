import numpy as np
import mmwave.dsp as dsp
from scipy.signal import sosfilt, savgol_filter
from scipy.ndimage import convolve1d
import time

from xwrl6432_adc_reader import XWRL6432AdcReader
import threading
from queue import Queue, Empty


def setup(
    num_chirps_per_frame=512,
    num_tx_ant=2,
    num_rx_ant=3,
    num_adc_samples=128,
    dig_out_sample_rate=5000,   # = 100 MHz / digOutputSampRate * 1000
    freq_slope_const=90,        # chriRfFreqSlope
    start_freq_const=59.75,     # chirpRfFreqStart (Ghz)
    ramp_end_time=30,           # chirpRampEndTime (us)
    idle_time_const=6,          # chirpIdleTime (us)
    pri=315e-6,
    min_range_bin=6,            # for range bin selection => approx 40 cm
    max_range_bin=21,           # for range bin selection => approx 120 cm
    frame_duration_seconds=0.1
):
    """
    Returns config struct
    """
    num_chirp_loops = num_chirps_per_frame // num_tx_ant

    config = {
        "num_chirps_per_frame": num_chirps_per_frame,
        "num_tx_ant": num_tx_ant,
        "num_rx_ant": num_rx_ant,
        "num_adc_samples": num_adc_samples,
        "num_chirp_loops": num_chirps_per_frame // num_tx_ant,
        "num_range_bins": num_adc_samples // 2,
        "dig_out_sample_rate": dig_out_sample_rate,
        "freq_slope_const": freq_slope_const,
        "start_freq_const": start_freq_const,
        "ramp_end_time": ramp_end_time,
        "idle_time_const": idle_time_const,
        "min_range_bin": min_range_bin,
        "max_range_bin": max_range_bin,
        "fs": int(1 / pri),
        "fs_actual": num_chirp_loops * (1 / frame_duration_seconds), # actual slow-time axis sample rate
        "frame_duration_seconds": frame_duration_seconds,
        "chirps_per_second": (1 / frame_duration_seconds) * (num_chirps_per_frame // num_tx_ant)
    }

    return config


def get_data_segment(file_path, start_frame, num_frames=50):
    """
    Retrieves a segment of given NPZ file for evaluation purposes (not needed for real-time operation)
    """
    with np.load(file_path, allow_pickle=True) as data:
        adc_data = data['adc_data']
        return adc_data[start_frame : start_frame + num_frames]


def preprocessing_magnitude_signal(adc_data_segment, config, range_bin):
    """
    Performs preprocessing on a segment of ADC data to yield the magnitude signal
    """
    slow_time_axis_radar_cube_1d = []

    for frame in adc_data_segment:
        # Use data from the first TX antenna only due to TX2 distorting the signal due to TDM-MIMO
        frame_tx0 = frame[:, ::2, :]

        # 1) Range-FFT
        radar_cube_1d = dsp.range_processing(
            adc_data=frame_tx0,
            window_type_1d=dsp.utils.Window.BLACKMAN  # same window as TI uses
        )
        # Only keep half of radar cube, as ADC data is real-valued
        radar_cube_1d = radar_cube_1d[..., :config["num_range_bins"]]

        # 2) Clutter Removal
        radar_cube_1d_clutter_removed = dsp.compensation.clutter_removal(radar_cube_1d, axis=0)

        # 3) Non-coherent combination of RX antennas for magnitude signal
        fft1d_abs = np.abs(radar_cube_1d_clutter_removed)
        fft1d_abs_non_coherent_sum = np.sum(fft1d_abs, axis=1)
        slow_time_axis_radar_cube_1d.append(fft1d_abs_non_coherent_sum[:, range_bin])

    return np.concatenate(slow_time_axis_radar_cube_1d)

def detect_range_bin(adc_data_segment, config):
    """
    Detects range bin containing the eyes
    """
    detection_results = []

    for frame in adc_data_segment:
        # 1) Range-FFT
        radar_cube_1d = dsp.range_processing(
            adc_data=frame,
            window_type_1d=dsp.utils.Window.BLACKMAN # same window as TI uses
        )
        # Only keep half of radar cube, as ADC data is real-valued
        radar_cube_1d = radar_cube_1d[..., :config["num_range_bins"]]

        # 2) Clutter Removal
        radar_cube_1d = dsp.compensation.clutter_removal(radar_cube_1d, axis=0)

        # 3) Doppler-FFT
        _, radar_cube_2d = dsp.doppler_processing(
            radar_cube=radar_cube_1d,
            num_tx_antennas=config["num_tx_ant"],
            clutter_removal_enabled=False,
            window_type_2d=dsp.utils.Window.HANNING # same window as TI uses
        )

        # 4) Non-coherently sum across virtual antennas (here: all virtual antennas can be used
        #       due to the distortions not mattering on a frame-level, only in time series within a frame)
        fft2d_abs = np.abs(radar_cube_2d)
        fft2d_abs_non_coherent_sum = np.sum(fft2d_abs, axis=1)

        # 5) Apply CA-CFAR
        fft2d_sum = 20 * np.log10(fft2d_abs_non_coherent_sum.astype(np.int64))
        # Apply CA-CFAR along slow-time axis
        thresholdDoppler, noiseFloorDoppler = np.apply_along_axis(func1d=dsp.ca_,
                                                                axis=0,
                                                                arr=fft2d_sum.T,
                                                                l_bound=22.27,
                                                                guard_len=2,
                                                                noise_len=25)

        # Apply CA-CFAR along fast-time axis
        thresholdRange, noiseFloorRange = np.apply_along_axis(func1d=dsp.ca_,
                                                                axis=0,
                                                                arr=fft2d_sum,
                                                                l_bound=21.62,
                                                                guard_len=2,
                                                                noise_len=5)

        # Identify the doppler and range bins which surpass the threshold
        thresholdDoppler, noiseFloorDoppler = thresholdDoppler.T, noiseFloorDoppler.T
        det_doppler_mask = (fft2d_sum > thresholdDoppler)
        det_range_mask = (fft2d_sum > thresholdRange)

        # Determine peak indices where Range and Doppler thresholds are both met
        range_doppler_mask_combined = (det_doppler_mask & det_range_mask)
        det_peaks_indices = np.argwhere(range_doppler_mask_combined == True)

        # 6) Post-process CA-CFAR results (the det_obj_2d_raw object assembly is taken from OpenRadar example)
        peakVals = fft2d_sum[det_peaks_indices[:, 0], det_peaks_indices[:, 1]]
        snr = peakVals - noiseFloorRange[det_peaks_indices[:, 0], det_peaks_indices[:, 1]]

        dtype_location = '(' + str(config["num_tx_ant"]) + ',)<f4'
        dtype_detObj2D = np.dtype({'names': ['rangeIdx', 'dopplerIdx', 'peakVal', 'location', 'SNR'],
                                    'formats': ['<i4', '<i4', '<f4', dtype_location, '<f4']})
        det_obj_2d_raw = np.zeros((det_peaks_indices.shape[0],), dtype=dtype_detObj2D)
        det_obj_2d_raw['rangeIdx'] = det_peaks_indices[:, 0].squeeze()
        det_obj_2d_raw['dopplerIdx'] = det_peaks_indices[:, 1].squeeze()
        det_obj_2d_raw['peakVal'] = peakVals.flatten()
        det_obj_2d_raw['SNR'] = snr.flatten()

        # Prune all detections in range bins outside the range
        min_range_bin = config["min_range_bin"]
        max_range_bin = config["max_range_bin"]
        mask = (det_obj_2d_raw['rangeIdx'] >= min_range_bin) & (det_obj_2d_raw['rangeIdx'] <= max_range_bin)
        det_obj_2d = det_obj_2d_raw[mask]

        # Group together all neighboring indices and take highest range bin number of furthest away group => eye portion
        if len(det_obj_2d['rangeIdx']) > 0:
            # 1) Get all unique range indices
            range_indices_unique = {item[0] for item in det_obj_2d}
            # Convert to sorted list
            range_indices_unique = sorted(list(range_indices_unique))

            # 2) Group neighboring range indices together
            if not range_indices_unique:
                groups = []
            else:
                groups = [[range_indices_unique[0]]]
                for i in range(1, len(range_indices_unique)):
                    # If the current index is a neighbor of the previous one
                    if range_indices_unique[i] == range_indices_unique[i-1] + 1:
                        groups[-1].append(range_indices_unique[i])
                    else:
                        # Else start a new group
                        groups.append([range_indices_unique[i]])

            if not groups:
                continue
            # 3) Furthest away group is the subject
            most_distant_group = groups[-1]
            # 4) Highest range bin of this group should be the subject's head
            final_result = max(most_distant_group)

            # final_result = det_obj_2d['rangeIdx'][np.argmax(det_obj_2d['peakVal'])]
            detection_results.append(final_result)

    # After all frames are processed, determine the range bin for the whole segment which occurs most often
    if detection_results:
        return max(set(detection_results), key=detection_results.count)
    else:
        return None

def detect_eye_blinks(magnitude_signal, config, sos_bp_filter_obj, last_blink_time, segment_start_time_seconds):
    """
    Detects eye blinks in the magnitude signal
    """

    # 1) Apply bandpass
    filtered_signal = sosfilt(sos_bp_filter_obj, magnitude_signal)

    # 2) Compute second-order derivative
    dt = 1 / config["fs_actual"]
    first_derivative = np.gradient(filtered_signal, dt)
    second_derivative = np.gradient(first_derivative, dt)

    # 3) Normalize
    second_derivative_abs = np.abs(second_derivative)
    second_derivative_abs_max = np.max(second_derivative_abs)
    second_derivative_normalized = second_derivative_abs / second_derivative_abs_max

    # 4) Apply SavGol filter for smoothing
    second_derivative_smoothed = savgol_filter(second_derivative_normalized, window_length=1501, polyorder=3, mode='mirror')

    # 5) CA-CFAR detection
    detections, _ = ca_cfar_1d(
        second_derivative_smoothed,
        guard_cells=400,
        training_cells=3000,
        alpha=2.3
    )

    # 6) Consolidate peaks (1000 are grouped together and only the highest is kept)
    final_indices = consolidate_peaks(detections, second_derivative_smoothed)

    # Only use detections within the center 50 % of the frame to mitigate the large window size of CA-CFAR
    segment_length = len(magnitude_signal)
    detection_region_start = segment_length // 4 # start of 25% of frame
    detection_region_stop = 3 * segment_length // 4 # start of 75% of frame

    valid_indices = []
    for i in final_indices:
        if detection_region_start <= i < detection_region_stop:
            valid_indices.append(i)

    # 7) Calculate final chirp occurence timestamps
    for index in valid_indices:
        # Calculate time of blink detection
        current_blink_time = segment_start_time_seconds + (index / config["chirps_per_second"])

        # Calculate duration since last blink and write to console
        if last_blink_time is not None:
            duration_since_last_blink = current_blink_time - last_blink_time
        else:
            # For the very first blink its timestamp is relative to the start
            duration_since_last_blink = current_blink_time
        print(f"Blink detected, duration since last blink: {duration_since_last_blink:.2f} seconds")
        last_blink_time = current_blink_time

    return last_blink_time

def ca_cfar_1d(signal_1d, guard_cells, training_cells, alpha):
    """
    Helper function for 1D CA-CFAR of non-radar signal (adapted from OpenRadar function for CA-CFAR)
    """

    # Calculate full kernel size
    num_cells_in_kernel = 2 * (training_cells + guard_cells) + 1

    # Define ca-cfar kernel
    kernel = np.ones(num_cells_in_kernel)
    start_of_guard = training_cells
    end_of_guard = training_cells + 2 * guard_cells
    kernel[start_of_guard : end_of_guard + 1] = 0

    # Divide each kernel element (each reference/training cell) by the sum of all training cells
    #   to estimate mean noise of training cells
    kernel /= np.sum(kernel)

    # Apply conv to compute the noise floor, use reflect to mitigate issues at the edges
    noise_floor = convolve1d(signal_1d, kernel, mode='reflect')

    # Calculate threshold
    threshold = noise_floor * alpha

    # Perform detection for all points
    detections = signal_1d > threshold

    return detections, threshold

def consolidate_peaks(detection_mask, signal_1d, separation_threshold=1024):
    """
    Helper function to consolidate groups of separation_threshold (eg 1000) into a single detection
        (max value of the 1000 detections)
    """
    # Get all peak indices
    peak_indices = np.where(detection_mask)[0]

    if peak_indices.size == 0:
        return np.array([], dtype=int)

    # Split the peak indices into groups, new group starts whenever the distance between
    #   peaks exceeds the separation_threshold
    splits = np.where(np.diff(peak_indices) > separation_threshold)[0] + 1
    peak_groups = np.split(peak_indices, splits)

    # For each group, find the single peak with the maximum value
    max_peaks = []
    for group in peak_groups:
        if group.size < 0:
            continue
        # Get the signal values for the current group of indices
        signal_values_in_group = signal_1d[group]

        # Get index containing max value within the group
        index_of_max_within_group = np.argmax(signal_values_in_group)

        # Map the group index back to original index
        peak_index = group[index_of_max_within_group]

        # Add single remaining peak to the list
        max_peaks.append(peak_index)

    return np.array(max_peaks, dtype=int)


def run_dsp_chain(queue, thread_stop_event, config, sos_bp_filter_obj, segment_duration_seconds):
    # Init vars
    last_blink_time = None
    adc_frame_buffer = []
    segment_start_time = 0.0

    frames_per_segment = int(segment_duration_seconds / config["frame_duration_seconds"])

    # create sliding window with 50% overlap
    hop_size = frames_per_segment // 2

    while not thread_stop_event.is_set():
        try:
            # Read frame from queue
            frame = queue.get(timeout=0.5)
            adc_frame_buffer.append(frame)

            # When full segment is read, process it, otherwise keep looping
            if len(adc_frame_buffer) >= frames_per_segment:
                # Convert list of frames to numpy array
                adc_segment = np.asarray(adc_frame_buffer)

                # FOR EVAL ONLY
                # start_time_measurement = time.perf_counter()

                # Determine range bin for the segment
                range_bin = detect_range_bin(adc_segment, config)
                if not range_bin:
                    print(f"No detected subject. Skipping to next segment..")
                    continue
                print(f"Detected range bin: {range_bin}")

                # Obtain magnitude signal
                magnitude_signal = preprocessing_magnitude_signal(adc_segment, config, range_bin)

                # Detect eye blinks
                last_blink_time = detect_eye_blinks(
                    magnitude_signal,
                    config,
                    sos_bp_filter_obj,
                    last_blink_time,
                    segment_start_time,
                )

                # Due to sliding window keep second half of the buffer and move it to the beginning
                adc_frame_buffer = adc_frame_buffer[hop_size:]

                # Increase segment start time by hop length duration (= half segment duration)
                segment_start_time += (segment_duration_seconds / 2.0)

                # FOR EVAL ONLY
                # end_time_measurement = time.perf_counter()
                # duration_ms = (end_time_measurement - start_time_measurement) * 1000
                # print(f"Processing duration for segment: {duration_ms:.2f} ms")


        except Empty:
            continue
        except Exception as e:
            print(f"Error occured during processing, exiting.. {e}")


if __name__ == '__main__':
    # Config
    BASE_PATH = "/home/leon/mmwave-radar-eye-blink-detection/"
    FILTER_FILE_PATH = BASE_PATH + "misc/bandpass_butter.npy"
    RADAR_CONFIG_PATH = "/home/leon/xWRL6432-adc-reader/radar_config/iwrl6432.cfg"
    RADAR_MMWAVE_CLI_SERIAL_PORT = "/dev/ttyACM1" # Windows e.g. COM5 => check in device manager
    SEGMENT_DURATION_SECONDS = 5

    # Init
    config = setup()
    data_queue = Queue()
    dsp_chain_thread_stop_event = threading.Event()
    sos_bp_filter_obj = np.load(FILTER_FILE_PATH)

    # Init IWRL6432 ADC reader
    adc_reader = XWRL6432AdcReader(
        radar_serial_port=RADAR_MMWAVE_CLI_SERIAL_PORT,
        radar_cfg_path=RADAR_CONFIG_PATH,
        out_queue=data_queue
    )

    # Init and start signal processing thread
    dsp_chain_thread = threading.Thread(
        target=run_dsp_chain,
        args=(data_queue, dsp_chain_thread_stop_event, config, sos_bp_filter_obj, SEGMENT_DURATION_SECONDS)
    )
    dsp_chain_thread.start()

    # Start ADC reader
    adc_reader.start_acquisition()

    print("Started blink detection. Press Strg+C to exit")

    # Loop endlessly until Keyboard interrupt
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print("Exiting..")
    finally:
        # Clean up
        dsp_chain_thread_stop_event.set()
        adc_reader.stop_acquisition()

        dsp_chain_thread.join()
        adc_reader.close()