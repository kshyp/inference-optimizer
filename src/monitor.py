import pynvml
import time
import threading
import csv
from dataclasses import dataclass, asdict
from typing import List, Optional

@dataclass
class GpuMetric:
    elapsed_sec: float
    gpu_util: int
    mem_used_gb: float
    temp_c: int
    clock_mhz: int
    estimated_power_w: float

class GpuMonitor:
    def __init__(self, sample_interval: float = 0.05, tdp_watts: float = 70.0):
        pynvml.nvmlInit()
        self.handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        self.sample_interval = sample_interval
        self.tdp_watts = tdp_watts
        self.metrics: List[GpuMetric] = []
        self._monitoring = False
        self._thread: Optional[threading.Thread] = None
        self._start_time: float = 0

    def _collect(self):
        while self._monitoring:
            util = pynvml.nvmlDeviceGetUtilizationRates(self.handle)
            mem = pynvml.nvmlDeviceGetMemoryInfo(self.handle)
            temp = pynvml.nvmlDeviceGetTemperature(self.handle, pynvml.NVML_TEMPERATURE_GPU)
            clock = pynvml.nvmlDeviceGetClockInfo(self.handle, pynvml.NVML_CLOCK_SM)
            estimated_power = (util.gpu / 100.0) * self.tdp_watts

            self.metrics.append(GpuMetric(
                elapsed_sec=time.time() - self._start_time,
                gpu_util=util.gpu,
                mem_used_gb=round(mem.used / 1e9, 2),
                temp_c=temp,
                clock_mhz=clock,
                estimated_power_w=round(estimated_power, 1)
            ))
            time.sleep(self.sample_interval)

    def start(self):
        self.metrics = []
        self._monitoring = True
        self._start_time = time.time()
        self._thread = threading.Thread(target=self._collect)
        self._thread.start()

    def stop(self):
        self._monitoring = False
        if self._thread:
            self._thread.join()

    def summary(self) -> dict:
        if not self.metrics:
            return {}
        utils = [m.gpu_util for m in self.metrics]
        powers = [m.estimated_power_w for m in self.metrics]
        temps = [m.temp_c for m in self.metrics]
        mems = [m.mem_used_gb for m in self.metrics]
        return {
            "samples": len(self.metrics),
            "duration_sec": round(self.metrics[-1].elapsed_sec, 2),
            "avg_gpu_util": round(sum(utils) / len(utils), 1),
            "max_gpu_util": max(utils),
            "avg_power_w": round(sum(powers) / len(powers), 1),
            "peak_memory_gb": max(mems),
            "temp_min_c": min(temps),
            "temp_max_c": max(temps),
        }

    def to_csv(self, filepath: str):
        with open(filepath, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(asdict(self.metrics[0]).keys()))
            writer.writeheader()
            for m in self.metrics:
                writer.writerow(asdict(m))

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.stop()
