import time
import random
import numpy as np
import json

# Attempt to import Numba for optional JIT compilation
try:
    from numba import jit
    NUMBA_AVAILABLE = True
except ImportError:
    NUMBA_AVAILABLE = False

# -------------------------------
# Utility: Convert NumPy objects to Python types
# -------------------------------
def convert_to_serializable(obj):
    """
    Recursively convert NumPy-specific types (e.g., np.float64, np.int64, np.ndarray)
    into native Python types so the results can be safely saved as JSON.
    """
    if isinstance(obj, dict):
        return {k: convert_to_serializable(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [convert_to_serializable(v) for v in obj]
    elif isinstance(obj, (np.integer,)):
        return int(obj)
    elif isinstance(obj, (np.floating,)):
        return float(obj)
    elif isinstance(obj, (np.ndarray,)):
        return obj.tolist()
    else:
        return obj

# -------------------------------
# Data generation functions
# -------------------------------
def generate_list_of_tuples(N, seed=42):
    """Generate a Python list containing (x, y) tuples of random floats."""
    # Fixing the random seed ensures reproducibility across runs
    random.seed(seed)
    return [(random.random(), random.random()) for _ in range(N)]

def generate_numpy_separate_arrays(N, seed=42):
    """Generate two separate NumPy arrays for x and y coordinates."""
    np.random.seed(seed)  # Ensures reproducibility
    x = np.random.rand(N)
    y = np.random.rand(N)
    return x, y

def generate_numpy_structured_array(N, seed=42):
    """Generate a NumPy structured array with 'x' and 'y' fields."""
    np.random.seed(seed)  # Ensures reproducibility
    data = np.zeros(N, dtype=[('x', 'f8'), ('y', 'f8')])
    data['x'] = np.random.rand(N)
    data['y'] = np.random.rand(N)
    return data

# -------------------------------
# Filtering operations
# -------------------------------
def filter_list_of_tuples(data):
    """Filter list of tuples for points inside the unit circle (x^2 + y^2 < 1)."""
    return [pt for pt in data if pt[0]**2 + pt[1]**2 < 1]

def filter_numpy_separate_arrays(x, y):
    """Filter separate NumPy arrays for points inside the unit circle."""
    mask = x**2 + y**2 < 1
    return x[mask], y[mask]

def filter_numpy_structured_array(data):
    """Filter a NumPy structured array for points inside the unit circle."""
    mask = data['x']**2 + data['y']**2 < 1
    return data[mask]

# Numba-accelerated version for separate arrays
if NUMBA_AVAILABLE:
    @jit(nopython=True)
    def filter_numpy_separate_arrays_numba(x, y):
        """
        Numba JIT-compiled version of the filter for separate NumPy arrays.
        This eliminates Python interpreter overhead and runs as optimized machine code.
        """
        mask = np.empty(len(x), dtype=np.bool_)
        for i in range(len(x)):
            mask[i] = x[i]**2 + y[i]**2 < 1
        return x[mask], y[mask]
else:
    def filter_numpy_separate_arrays_numba(x, y):
        raise RuntimeError("Numba not available.")

# -------------------------------
# Benchmark function
# -------------------------------
def benchmark(N=1_000_000, trials=5, seed=42, warmup=True, use_numba=False):
    """
    Run performance benchmarks for each implementation:
    - Python list of tuples
    - NumPy separate arrays
    - NumPy structured array
    - Optional: Numba-accelerated version
    """
    results = {}

    # Data setup
    list_data = generate_list_of_tuples(N, seed)
    x_sep, y_sep = generate_numpy_separate_arrays(N, seed)
    structured_data = generate_numpy_structured_array(N, seed)

    # Warm-up phase: helps stabilize timing results by loading data into memory
    # and (if using Numba) triggering JIT compilation before actual measurements.
    if warmup:
        filter_list_of_tuples(list_data)
        filter_numpy_separate_arrays(x_sep, y_sep)
        filter_numpy_structured_array(structured_data)
        if use_numba and NUMBA_AVAILABLE:
            filter_numpy_separate_arrays_numba(x_sep, y_sep)

    # -------------------------------
    # Benchmark: Python list of tuples
    # -------------------------------
    list_times = []
    for _ in range(trials):
        start = time.perf_counter()  # High-precision timer for benchmarking
        filter_list_of_tuples(list_data)
        end = time.perf_counter()
        list_times.append(end - start)
    results["list_of_tuples"] = {
        "mean_time_sec": np.mean(list_times),
        "min_time_sec": np.min(list_times),
        "max_time_sec": np.max(list_times),
    }

    # -------------------------------
    # Benchmark: NumPy separate arrays
    # -------------------------------
    numpy_sep_times = []
    for _ in range(trials):
        start = time.perf_counter()
        filter_numpy_separate_arrays(x_sep, y_sep)
        end = time.perf_counter()
        numpy_sep_times.append(end - start)
    results["numpy_separate_arrays"] = {
        "mean_time_sec": np.mean(numpy_sep_times),
        "min_time_sec": np.min(numpy_sep_times),
        "max_time_sec": np.max(numpy_sep_times),
    }

    # -------------------------------
    # Benchmark: NumPy structured array
    # -------------------------------
    numpy_struct_times = []
    for _ in range(trials):
        start = time.perf_counter()
        filter_numpy_structured_array(structured_data)
        end = time.perf_counter()
        numpy_struct_times.append(end - start)
    results["numpy_structured_array"] = {
        "mean_time_sec": np.mean(numpy_struct_times),
        "min_time_sec": np.min(numpy_struct_times),
        "max_time_sec": np.max(numpy_struct_times),
    }

    # -------------------------------
    # Benchmark: Numba-accelerated arrays
    # -------------------------------
    if use_numba and NUMBA_AVAILABLE:
        numba_times = []
        for _ in range(trials):
            start = time.perf_counter()
            filter_numpy_separate_arrays_numba(x_sep, y_sep)
            end = time.perf_counter()
            numba_times.append(end - start)
        results["numba_numpy_separate_arrays"] = {
            "mean_time_sec": np.mean(numba_times),
            "min_time_sec": np.min(numba_times),
            "max_time_sec": np.max(numba_times),
        }

    return results

# -------------------------------
# Main Execution
# -------------------------------
def main():
    # Run the benchmark for 1 million points, using 5 trials and enabling Numba
    res = benchmark(N=1_000_000, trials=5, seed=42, warmup=True, use_numba=True)

    # Convert results into a JSON-serializable format
    res_clean = convert_to_serializable(res)

    # Print results in JSON format
    print("\nBenchmark Results (JSON):")
    print(json.dumps(res_clean, indent=2))

    # Print results in table format for easy reading
    print("\nBenchmark Results (Table):")
    for method, stats in res_clean.items():
        print(f"{method:30} | mean: {stats['mean_time_sec']:.6f} s | "
              f"min: {stats['min_time_sec']:.6f} s | max: {stats['max_time_sec']:.6f} s")

if __name__ == "__main__":
    main()
