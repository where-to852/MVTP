import logging
import os
import random
import time
from contextlib import nullcontext
from typing import Any, Dict, List, Optional

import torch

try:
    import psutil
except ImportError:  # pragma: no cover - psutil may be unavailable
    psutil = None

try:
    from torch.profiler import ProfilerActivity, profile as torch_profile
except ImportError:  # pragma: no cover - torch.profiler may be unavailable
    ProfilerActivity = None
    torch_profile = None


logger = logging.getLogger(__name__)


class _ProfilingSection:
    """Context manager for a single profiling section."""

    def __init__(self, profiler: "DetailedPerformanceProfiler", name: str, metadata: Optional[Dict[str, Any]] = None):
        self.profiler = profiler
        self.name = name
        self.metadata = metadata or {}
        self.start_time = None
        self.cuda_before = None
        self.cpu_before = None
        self.profiler_ctx = None

    def __enter__(self):
        if not self.profiler.enabled:
            return self

        if self.profiler.sync_cuda and self.profiler.cuda_available:
            torch.cuda.synchronize(self.profiler.device)

        if self.profiler.track_cuda_memory and self.profiler.cuda_available:
            try:
                torch.cuda.reset_peak_memory_stats(self.profiler.device)
                self.cuda_before = torch.cuda.memory_allocated(self.profiler.device)
            except RuntimeError as exc:  # pragma: no cover
                logger.warning(f"Failed to reset CUDA peak memory stats: {exc}")

        if self.profiler.track_cpu_memory and self.profiler.process is not None:
            self.cpu_before = self.profiler.process.memory_info().rss

        if self.profiler.collect_flops and self.profiler._can_profile_flops:
            self.profiler_ctx = self.profiler._build_profiler()  # Build dedicated profiler context
            if self.profiler_ctx is not None:
                self.profiler_ctx.__enter__()

        self.start_time = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc, tb):
        if not self.profiler.enabled:
            return False

        if self.start_time is None:
            return False

        if self.profiler.sync_cuda and self.profiler.cuda_available:
            torch.cuda.synchronize(self.profiler.device)

        duration_ms = (time.perf_counter() - self.start_time) * 1000.0

        cuda_metrics: Dict[str, Optional[float]] = {
            'allocated_mb': None,
            'peak_mb': None
        }

        if self.profiler.track_cuda_memory and self.profiler.cuda_available:
            try:
                peak_bytes = torch.cuda.max_memory_allocated(self.profiler.device)
                current_bytes = torch.cuda.memory_allocated(self.profiler.device)
                cuda_metrics['peak_mb'] = peak_bytes / (1024 ** 2)
                if self.cuda_before is not None:
                    cuda_metrics['allocated_mb'] = max(0.0, (current_bytes - self.cuda_before) / (1024 ** 2))
            except RuntimeError as exc:  # pragma: no cover
                logger.warning(f"Failed to read CUDA memory stats: {exc}")

        cpu_mb = None
        if self.profiler.track_cpu_memory and self.profiler.process is not None:
            try:
                rss_after = self.profiler.process.memory_info().rss
                if self.cpu_before is not None:
                    cpu_mb = max(0.0, (rss_after - self.cpu_before) / (1024 ** 2))
            except Exception as exc:  # pragma: no cover - psutil error
                logger.warning(f"Failed to read CPU memory stats: {exc}")

        flops_value = None
        if self.profiler_ctx is not None:
            try:
                self.profiler_ctx.__exit__(exc_type, exc, tb)
                events = self.profiler_ctx.key_averages()
                flops_value = float(sum(evt.flops or 0 for evt in events))
            except Exception as profiling_exc:  # pragma: no cover - profiler error
                logger.warning(f"FLOPs profiling failed: {profiling_exc}")
                flops_value = None

        metrics = {
            'name': self.name,
            'time_ms': duration_ms,
            'cuda_memory': cuda_metrics,
            'cpu_memory_mb': cpu_mb,
            'flops': flops_value,
            'metadata': dict(self.metadata),
        }

        self.profiler._record_section(metrics)
        return False


class DetailedPerformanceProfiler:
    """Records fine-grained performance metrics during inference."""

    def __init__(
        self,
        *,
        enabled: bool,
        device: Optional[torch.device] = None,
        track_cuda_memory: bool = True,
        track_cpu_memory: bool = False,
        track_flops: bool = False,
        sync_cuda: bool = True,
        global_metadata: Optional[Dict[str, Any]] = None,
    ):
        self.enabled = enabled
        self.device = device or (torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu'))
        self.track_cuda_memory = track_cuda_memory
        self.track_cpu_memory = track_cpu_memory and psutil is not None
        self.collect_flops = track_flops
        self.sync_cuda = sync_cuda
        self.global_metadata = global_metadata or {}
        self.sections: List[Dict[str, Any]] = []
        self.process = psutil.Process(os.getpid()) if (self.track_cpu_memory and psutil is not None) else None

        self.cuda_available = torch.cuda.is_available() and (self.device.type == 'cuda')
        self._can_profile_flops = bool(torch_profile and ProfilerActivity and self.collect_flops)
        if self.collect_flops and not self._can_profile_flops:
            logger.warning("FLOPs profiling is not supported in this environment; disabling.")
            self.collect_flops = False

    def _build_profiler(self):
        if not self._can_profile_flops:
            return None

        activities = [ProfilerActivity.CPU]
        if self.cuda_available:
            activities.append(ProfilerActivity.CUDA)

        return torch_profile(
            activities=activities,
            record_shapes=False,
            profile_memory=False,
            with_stack=False,
            with_flops=True,
        )

    def section(self, name: str, metadata: Optional[Dict[str, Any]] = None):
        if not self.enabled:
            return nullcontext()
        return _ProfilingSection(self, name, metadata)

    def _record_section(self, metrics: Dict[str, Any]):
        self.sections.append(metrics)

    def reset(self):
        self.sections.clear()

    def as_serializable(self) -> Dict[str, Any]:
        if not self.enabled:
            return {}
        return {
            'global_metadata': dict(self.global_metadata),
            'sections': list(self.sections),
        }


def _parse_sample_rate(config: Dict[str, Any]) -> float:
    """Parse sampling rate and clamp to [0, 1]."""
    env_rate = os.getenv('MVTP_PROFILE_SAMPLE_RATE')
    sample_rate = None
    if env_rate is not None:
        sample_rate = env_rate
    elif 'sample_rate' in config:
        sample_rate = config.get('sample_rate')
    if sample_rate is None:
        return 0.1  # Default 10% sampling
    try:
        sample_rate = float(sample_rate)
    except (TypeError, ValueError):
        sample_rate = 0.1
    return max(0.0, min(1.0, sample_rate))


def create_performance_profiler(config: Optional[Dict[str, Any]] = None, device: Optional[torch.device] = None) -> Optional[DetailedPerformanceProfiler]:
    """Create a performance profiler from config or environment variables."""

    config = config or {}
    env_enabled = os.getenv('MVTP_PROFILE_ENABLED', '0') == '1'
    enabled = bool(config.get('enabled')) or env_enabled
    if not enabled:
        return None

    sample_rate = _parse_sample_rate(config)
    if sample_rate <= 0.0:
        return None
    sampled = random.random() <= sample_rate
    if not sampled:
        return None

    force_full_metrics = config.get('sample_full_metrics')
    if force_full_metrics is None:
        env_force = os.getenv('MVTP_PROFILE_FULL_METRICS')
        if env_force is None:
            force_full_metrics = True if sample_rate < 1.0 else False
        else:
            force_full_metrics = env_force == '1'

    track_cuda_memory = config.get('track_cuda_memory', True)
    if force_full_metrics:
        track_cpu_memory = True
        track_flops = True
    else:
        track_cpu_memory = config.get('track_cpu_memory', False) or os.getenv('MVTP_PROFILE_CPU', '0') == '1'
        track_flops = config.get('track_flops', False) or os.getenv('MVTP_PROFILE_FLOPS', '0') == '1'
    sync_cuda = config.get('sync_cuda', True)
    global_metadata = dict(config.get('metadata', {}))
    global_metadata.setdefault('profiling_sample_rate', sample_rate)
    global_metadata.setdefault('profiling_sampled', sampled)

    profiler = DetailedPerformanceProfiler(
        enabled=True,
        device=device,
        track_cuda_memory=track_cuda_memory,
        track_cpu_memory=track_cpu_memory,
        track_flops=track_flops,
        sync_cuda=sync_cuda,
        global_metadata=global_metadata,
    )

    return profiler


def noop_profiler_section(*args, **kwargs):
    """No-op profiling context manager."""
    return nullcontext()
