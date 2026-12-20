"""
Token Statistics Module

Tracks per-stage token retention counts, compression ratios, and timing.
"""

import torch
import logging
from typing import Dict, List, Any, Optional
from dataclasses import dataclass, field
import json
import time
from pathlib import Path

logger = logging.getLogger(__name__)

_BASE_DIR = Path(__file__).resolve().parents[1]
_PROFILE_OUTPUT_ROOT = _BASE_DIR / "results" / "performance_profiles"


@dataclass
class TokenStatistics:
    """Per-sample token pruning statistics."""
    
    # Original token count
    original_tokens: int = 0
    
    # Retained tokens per stage
    vision_selection_tokens: int = 0
    text_selection_tokens: int = 0
    clustering_tokens: int = 0
    final_tokens: int = 0
    
    # Retention / compression ratios
    vision_selection_ratio: float = 0.0
    text_selection_ratio: float = 0.0
    clustering_ratio: float = 0.0
    overall_compression_ratio: float = 0.0
    
    # Strategy names
    vision_selection_method: str = "unknown"
    text_selection_method: str = "similarity"
    clustering_method: str = "unknown"
    
    # Timing statistics
    selection_time_ms: float = 0.0  # Total selection time (vision + text)
    vision_selection_time_ms: float = 0.0  # Vision selection time
    text_selection_time_ms: float = 0.0  # Text selection time
    clustering_time_ms: float = 0.0
    total_time_ms: float = 0.0
    
    # Score statistics
    avg_cls_score: float = 0.0
    avg_text_similarity: float = 0.0
    max_cls_score: float = 0.0
    min_cls_score: float = 0.0
    
    # Experiment metadata
    experiment_name: str = "unknown"
    timestamp: str = field(default_factory=lambda: str(int(time.time())))
    detailed_metrics: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert statistics to dictionary."""
        return {
            'original_tokens': self.original_tokens,
            'vision_selection_tokens': self.vision_selection_tokens,
            'text_selection_tokens': self.text_selection_tokens,
            'clustering_tokens': self.clustering_tokens,
            'final_tokens': self.final_tokens,
            'vision_selection_ratio': self.vision_selection_ratio,
            'text_selection_ratio': self.text_selection_ratio,
            'clustering_ratio': self.clustering_ratio,
            'overall_compression_ratio': self.overall_compression_ratio,
            'vision_selection_method': self.vision_selection_method,
            'text_selection_method': self.text_selection_method,
            'clustering_method': self.clustering_method,
            'selection_time_ms': self.selection_time_ms,
            'vision_selection_time_ms': self.vision_selection_time_ms,
            'text_selection_time_ms': self.text_selection_time_ms,
            'clustering_time_ms': self.clustering_time_ms,
            'total_time_ms': self.total_time_ms,
            'avg_cls_score': self.avg_cls_score,
            'avg_text_similarity': self.avg_text_similarity,
            'max_cls_score': self.max_cls_score,
            'min_cls_score': self.min_cls_score,
            'experiment_name': self.experiment_name,
            'timestamp': self.timestamp,
            'detailed_metrics': self.detailed_metrics,
        }
    
    def __str__(self) -> str:
        """Format statistics as a readable summary."""
        return f"""
Token Pruning Report [{self.experiment_name}]
{'='*50}
Original tokens: {self.original_tokens}
Vision selection retained: {self.vision_selection_tokens} (ratio: {self.vision_selection_ratio:.2%})
Text selection retained: {self.text_selection_tokens} (ratio: {self.text_selection_ratio:.2%})  
Post-clustering retained: {self.clustering_tokens} (ratio: {self.clustering_ratio:.2%})
Final tokens: {self.final_tokens}
Overall retention ratio: {self.overall_compression_ratio:.2%}

Methods:
- Vision selection: {self.vision_selection_method}
- Text selection: {self.text_selection_method}
- Clustering: {self.clustering_method}

Timing:
- Selection time: {self.selection_time_ms:.2f}ms
- Clustering time: {self.clustering_time_ms:.2f}ms
- Total time: {self.total_time_ms:.2f}ms

Scores:
- CLS mean: {self.avg_cls_score:.4f}
- CLS max: {self.max_cls_score:.4f}
- CLS min: {self.min_cls_score:.4f}
- Text similarity mean: {self.avg_text_similarity:.4f}
"""


class TokenStatisticsCollector:
    """Collector for per-sample and batch token statistics."""
    
    def __init__(self, experiment_name: str = "unknown"):
        self.stats = TokenStatistics(experiment_name=experiment_name)
        self.start_time = None
        self.selection_start_time = None
        self.vision_selection_start_time = None
        self.text_selection_start_time = None
        self.clustering_start_time = None
        self.profile_sample_index = 0
        
        # Accumulated batch statistics
        self.batch_stats = []
        self.current_batch_count = 0
        
    def start_timing(self):
        """Start total sample timer."""
        self.start_time = time.time()
        logger.debug("Started token statistics timer")
        
    def start_selection_timing(self):
        """Start selection timer."""
        self.selection_start_time = time.time()
        
    def end_selection_timing(self):
        """Stop selection timer."""
        if self.selection_start_time:
            self.stats.selection_time_ms = (time.time() - self.selection_start_time) * 1000
            
    def start_vision_selection_timing(self):
        """Start vision selection timer."""
        self.vision_selection_start_time = time.time()
        
    def end_vision_selection_timing(self):
        """Stop vision selection timer."""
        if self.vision_selection_start_time:
            self.stats.vision_selection_time_ms = (time.time() - self.vision_selection_start_time) * 1000
            
    def start_text_selection_timing(self):
        """Start text selection timer."""
        self.text_selection_start_time = time.time()
        
    def end_text_selection_timing(self):
        """Stop text selection timer."""
        if self.text_selection_start_time:
            self.stats.text_selection_time_ms = (time.time() - self.text_selection_start_time) * 1000
            
    def start_clustering_timing(self):
        """Start clustering timer."""
        self.clustering_start_time = time.time()
        
    def end_clustering_timing(self):
        """Stop clustering timer."""
        if self.clustering_start_time:
            self.stats.clustering_time_ms = (time.time() - self.clustering_start_time) * 1000
    
    def end_timing(self):
        """Stop total sample timer."""
        if self.start_time:
            self.stats.total_time_ms = (time.time() - self.start_time) * 1000
            logger.debug(f"Finished timing: total {self.stats.total_time_ms:.2f}ms")
    
    def record_original_tokens(self, num_tokens: int):
        """Record original visual token count."""
        self.stats.original_tokens = num_tokens
        logger.debug(f"Original tokens: {num_tokens}")
    
    def record_vision_selection(self, indices: torch.Tensor, method: str = "unknown"):
        """Record vision selection count and method."""
        num_selected = indices.shape[1] if len(indices.shape) > 1 else len(indices)
        self.stats.vision_selection_tokens = num_selected
        self.stats.vision_selection_method = method
        
        if self.stats.original_tokens > 0:
            self.stats.vision_selection_ratio = num_selected / self.stats.original_tokens
            
        logger.debug(f"Vision selection: {num_selected} tokens (method={method})")
    
    def record_text_selection(self, indices: torch.Tensor, method: str = "similarity"):
        """Record text selection count and method."""
        num_selected = indices.shape[1] if len(indices.shape) > 1 else len(indices)
        self.stats.text_selection_tokens = num_selected
        self.stats.text_selection_method = method
        
        if self.stats.original_tokens > 0:
            self.stats.text_selection_ratio = num_selected / self.stats.original_tokens
            
        logger.debug(f"Text selection: {num_selected} tokens (method={method})")
    
    def record_clustering(self, final_features: torch.Tensor, method: str = "unknown"):
        """Record clustering token count and method."""
        num_clustered = final_features.shape[1] if len(final_features.shape) > 1 else len(final_features)
        self.stats.clustering_tokens = num_clustered
        self.stats.clustering_method = method
        
        if self.stats.original_tokens > 0:
            self.stats.clustering_ratio = num_clustered / self.stats.original_tokens
            
        logger.debug(f"Clustering: {num_clustered} tokens (method={method})")
    
    def record_final_tokens(self, final_features: torch.Tensor):
        """Record final visual token count."""
        num_final = final_features.shape[1] if len(final_features.shape) > 1 else len(final_features)
        self.stats.final_tokens = num_final
        
        if self.stats.original_tokens > 0:
            self.stats.overall_compression_ratio = num_final / self.stats.original_tokens
            
        # Finalize total elapsed time before appending to batch
        self.end_timing()
            
        # Append current sample stats to batch
        self._add_to_batch()
            
        logger.debug(f"Final tokens: {num_final}")
    
    def _add_to_batch(self):
        """Append current sample statistics to batch history."""
        current_stats = TokenStatistics(
            original_tokens=self.stats.original_tokens,
            vision_selection_tokens=self.stats.vision_selection_tokens,
            text_selection_tokens=self.stats.text_selection_tokens,
            clustering_tokens=self.stats.clustering_tokens,
            final_tokens=self.stats.final_tokens,
            vision_selection_ratio=self.stats.vision_selection_ratio,
            text_selection_ratio=self.stats.text_selection_ratio,
            clustering_ratio=self.stats.clustering_ratio,
            overall_compression_ratio=self.stats.overall_compression_ratio,
            vision_selection_method=self.stats.vision_selection_method,
            text_selection_method=self.stats.text_selection_method,
            clustering_method=self.stats.clustering_method,
            selection_time_ms=self.stats.selection_time_ms,
            vision_selection_time_ms=self.stats.vision_selection_time_ms,
            text_selection_time_ms=self.stats.text_selection_time_ms,
            clustering_time_ms=self.stats.clustering_time_ms,
            total_time_ms=self.stats.total_time_ms,
            avg_cls_score=self.stats.avg_cls_score,
            avg_text_similarity=self.stats.avg_text_similarity,
            max_cls_score=self.stats.max_cls_score,
            min_cls_score=self.stats.min_cls_score,
            experiment_name=self.stats.experiment_name,
            timestamp=str(int(time.time())),
            detailed_metrics=dict(self.stats.detailed_metrics),
        )
        
        self.batch_stats.append(current_stats)
        self.current_batch_count += 1
        
        # Reset per-sample stats for next input
        self._reset_current_stats()

    def record_detailed_metrics(self, metrics: Dict[str, Any]):
        """Record fine-grained profiler metrics."""
        if metrics:
            self.stats.detailed_metrics = metrics
            self.profile_sample_index += 1
            self._write_profile_metrics(metrics)

    def _write_profile_metrics(self, metrics: Dict[str, Any]):
        """Persist profiler metrics to a JSONL file."""
        if not metrics:
            return

        experiment_name = self.stats.experiment_name or "unknown"
        try:
            _PROFILE_OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
            experiment_dir = _PROFILE_OUTPUT_ROOT / experiment_name
            experiment_dir.mkdir(parents=True, exist_ok=True)
            file_path = experiment_dir / f"profile_{experiment_name}.jsonl"
            payload = {
                'experiment_name': experiment_name,
                'sample_index': self.profile_sample_index,
                'timestamp': int(time.time()),
                'metrics': metrics
            }
            with open(file_path, 'a', encoding='utf-8') as f:
                json.dump(payload, f, ensure_ascii=False)
                f.write('\n')
        except Exception as exc:
            logger.warning(f"Failed to save profiler metrics: {exc}")
    
    def _reset_current_stats(self):
        """Reset per-sample statistics while keeping experiment name."""
        experiment_name = self.stats.experiment_name
        self.stats = TokenStatistics(experiment_name=experiment_name)
        self.start_time = None
        self.selection_start_time = None
        self.vision_selection_start_time = None
        self.text_selection_start_time = None
        self.clustering_start_time = None
    
    def record_cls_scores(self, cls_scores: torch.Tensor):
        """Record CLS attention score summary."""
        if cls_scores is not None and len(cls_scores.shape) > 0:
            flat_scores = cls_scores.flatten()
            self.stats.avg_cls_score = float(torch.mean(flat_scores))
            self.stats.max_cls_score = float(torch.max(flat_scores))
            self.stats.min_cls_score = float(torch.min(flat_scores))
    
    def record_text_similarity(self, similarity_scores: torch.Tensor):
        """Record text similarity score summary."""
        if similarity_scores is not None and len(similarity_scores.shape) > 0:
            flat_scores = similarity_scores.flatten()
            self.stats.avg_text_similarity = float(torch.mean(flat_scores))
    
    def get_statistics(self) -> TokenStatistics:
        """Return current sample statistics."""
        return self.stats
    
    def print_statistics(self):
        """Print current sample statistics."""
        print(str(self.stats))
    
    def save_statistics(self, file_path: str):
        """Save current sample statistics to a JSON file."""
        try:
            with open(file_path, 'w', encoding='utf-8') as f:
                json.dump(self.stats.to_dict(), f, indent=2, ensure_ascii=False)
            logger.info(f"Statistics saved to: {file_path}")
        except Exception as e:
            logger.error(f"Failed to save statistics: {e}")
    
    def get_batch_count(self) -> int:
        """Return number of processed samples."""
        return self.current_batch_count
    
    def get_batch_summary(self) -> Dict[str, Any]:
        """Return aggregated batch statistics summary."""
        if not self.batch_stats:
            return {
                'sample_count': 0,
                'message': 'No statistics collected'
            }
        
        # Compute averages
        avg_original = sum(s.original_tokens for s in self.batch_stats) / len(self.batch_stats)
        avg_final = sum(s.final_tokens for s in self.batch_stats) / len(self.batch_stats)
        avg_compression = sum(s.overall_compression_ratio for s in self.batch_stats) / len(self.batch_stats)
        avg_vision_ratio = sum(s.vision_selection_ratio for s in self.batch_stats) / len(self.batch_stats)
        avg_text_ratio = sum(s.text_selection_ratio for s in self.batch_stats) / len(self.batch_stats)
        avg_clustering_ratio = sum(s.clustering_ratio for s in self.batch_stats) / len(self.batch_stats)
        
        # Compute total elapsed times
        total_selection_time = sum(s.selection_time_ms for s in self.batch_stats)
        total_vision_selection_time = sum(s.vision_selection_time_ms for s in self.batch_stats)
        total_text_selection_time = sum(s.text_selection_time_ms for s in self.batch_stats)
        total_clustering_time = sum(s.clustering_time_ms for s in self.batch_stats)
        total_time = sum(s.total_time_ms for s in self.batch_stats)
        
        # Fall back to sum of stage times if total_time is zero
        if total_time == 0 and (total_selection_time > 0 or total_clustering_time > 0):
            total_time = total_selection_time + total_clustering_time
        
        return {
            'experiment_name': self.batch_stats[0].experiment_name,
            'sample_count': len(self.batch_stats),
            'average_stats': {
                'original_tokens': avg_original,
                'final_tokens': avg_final,
                'overall_compression_ratio': avg_compression,
                'vision_selection_ratio': avg_vision_ratio,
                'text_selection_ratio': avg_text_ratio,
                'clustering_ratio': avg_clustering_ratio
            },
            'total_time_stats': {
                'total_selection_time_ms': total_selection_time,
                'total_vision_selection_time_ms': total_vision_selection_time,
                'total_text_selection_time_ms': total_text_selection_time,
                'total_clustering_time_ms': total_clustering_time,
                'total_time_ms': total_time,
                'avg_time_per_sample_ms': total_time / len(self.batch_stats)
            },
            'methods': {
                'vision_selection_method': self.batch_stats[0].vision_selection_method,
                'text_selection_method': self.batch_stats[0].text_selection_method,
                'clustering_method': self.batch_stats[0].clustering_method
            }
        }
    
    def print_batch_summary(self):
        """Print aggregated batch statistics summary."""
        summary = self.get_batch_summary()
        
        if summary['sample_count'] == 0:
            print(summary['message'])
            return
        
        print(f"""
{'='*60}
Token Pruning Batch Summary [{summary['experiment_name']}]
{'='*60}
Samples processed: {summary['sample_count']}

Average tokens:
- Original tokens: {summary['average_stats']['original_tokens']:.1f}
- Final tokens: {summary['average_stats']['final_tokens']:.1f}
- Overall retention ratio: {summary['average_stats']['overall_compression_ratio']:.2%}

Average per-stage retention:
- Vision selection: {summary['average_stats']['vision_selection_ratio']:.2%}
- Text selection: {summary['average_stats']['text_selection_ratio']:.2%}
- Clustering: {summary['average_stats']['clustering_ratio']:.2%}

Timing:
- Total selection time: {summary['total_time_stats']['total_selection_time_ms']:.1f}ms
  - Vision selection: {summary['total_time_stats']['total_vision_selection_time_ms']:.1f}ms
  - Text selection: {summary['total_time_stats']['total_text_selection_time_ms']:.1f}ms
- Total clustering time: {summary['total_time_stats']['total_clustering_time_ms']:.1f}ms
- Total time: {summary['total_time_stats']['total_time_ms']:.1f}ms
- Mean time per sample: {summary['total_time_stats']['avg_time_per_sample_ms']:.1f}ms

Methods:
- Vision selection: {summary['methods']['vision_selection_method']}
- Text selection: {summary['methods']['text_selection_method']}
- Clustering: {summary['methods']['clustering_method']}
{'='*60}
""")
    
    def save_batch_summary(self, file_path: str):
        """Save batch statistics summary to a JSON file."""
        try:
            summary = self.get_batch_summary()
            summary['detailed_stats'] = [s.to_dict() for s in self.batch_stats]
            
            with open(file_path, 'w', encoding='utf-8') as f:
                json.dump(summary, f, indent=2, ensure_ascii=False)
            logger.info(f"Batch statistics summary saved to: {file_path}")
        except Exception as e:
            logger.error(f"Failed to save batch statistics summary: {e}")
    
    def clear_batch_stats(self):
        """Clear accumulated batch statistics."""
        self.batch_stats = []
        self.current_batch_count = 0


class GlobalTokenStatistics:
    """Global manager for token statistics collectors."""
    
    def __init__(self):
        self.collectors: List[TokenStatisticsCollector] = []
        self.current_collector: Optional[TokenStatisticsCollector] = None
    
    def start_collection(self, experiment_name: str = "unknown") -> TokenStatisticsCollector:
        """Start a new statistics collection session."""
        collector = TokenStatisticsCollector(experiment_name)
        collector.start_timing()
        self.current_collector = collector
        self.collectors.append(collector)
        return collector
    
    def get_current_collector(self) -> Optional[TokenStatisticsCollector]:
        """Return the active statistics collector."""
        return self.current_collector
    
    def end_current_collection(self):
        """End the active statistics collection session."""
        if self.current_collector:
            self.current_collector.end_timing()
            self.current_collector = None
    
    def get_all_statistics(self) -> List[TokenStatistics]:
        """Return statistics from all collectors."""
        return [collector.get_statistics() for collector in self.collectors]
    
    def print_summary(self):
        """Print summary across all collectors."""
        if not self.collectors:
            print("No token statistics available.")
            return
            
        print(f"\n{'='*60}")
        print(f"Token Pruning Summary ({len(self.collectors)} runs)")
        print(f"{'='*60}")
        
        for i, stats in enumerate(self.get_all_statistics()):
            print(f"\nRun {i+1}: {stats.experiment_name}")
            print(f"Original->Final: {stats.original_tokens}->{stats.final_tokens} "
                  f"(retention: {stats.overall_compression_ratio:.2%})")
            print(f"Per-stage retained: Vision={stats.vision_selection_tokens}, "
                  f"Text={stats.text_selection_tokens}, Clustering={stats.clustering_tokens}")
    
    def save_all_statistics(self, file_path: str):
        """Save statistics from all collectors to a JSON file."""
        try:
            all_stats = [stats.to_dict() for stats in self.get_all_statistics()]
            with open(file_path, 'w', encoding='utf-8') as f:
                json.dump(all_stats, f, indent=2, ensure_ascii=False)
            logger.info(f"All statistics saved to: {file_path}")
        except Exception as e:
            logger.error(f"Failed to save all statistics: {e}")


# Global statistics manager singleton
_global_stats_manager = GlobalTokenStatistics()

def get_global_statistics_manager() -> GlobalTokenStatistics:
    """Return the global statistics manager."""
    return _global_stats_manager

def start_token_statistics(experiment_name: str = "unknown") -> TokenStatisticsCollector:
    """Start token statistics collection."""
    return _global_stats_manager.start_collection(experiment_name)

def end_token_statistics():
    """End token statistics collection."""
    _global_stats_manager.end_current_collection()

def get_current_token_collector() -> Optional[TokenStatisticsCollector]:
    """Return the active token statistics collector."""
    return _global_stats_manager.get_current_collector()

def print_token_statistics_summary():
    """Print summary for the active token statistics collector."""
    collector = get_current_token_collector()
    if collector:
        collector.print_batch_summary()
    else:
        print("No active token statistics collector.")

def save_token_statistics_summary(file_path: str):
    """Save summary for the active token statistics collector."""
    collector = get_current_token_collector()
    if collector:
        collector.save_batch_summary(file_path)
    else:
        print("No active token statistics collector.")

def get_token_batch_count() -> int:
    """Return number of processed samples in the active collector."""
    collector = get_current_token_collector()
    return collector.get_batch_count() if collector else 0
