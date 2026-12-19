"""BSPHawkes: Backward Shrinking Processes for fault localisation."""

from .alarms import first_alarm_times, onset_times
from .onset_rarity import OnsetRarity
from .graph import hop_distances, reverse_edges, shuffled_edges, random_edges
from .bsp import BSP, origin_scores, posterior, credible_set, calibrate_temperature
from .metrics import fair_rank_metrics, fair_hit_at_k, bootstrap_ci, paired_comparison

__version__ = "1.0.0"
