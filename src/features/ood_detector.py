"""
VYRA Out-of-Distribution (OOD) Detector & Acoustic Manifold Guardrail.

Calibrated strictly on the verified RAVDESS training manifold (1,440 utterances, 24 actors)
using frozen WavLM Base Plus Layer 5 global concatenation representations (1,536-dim).

Supports unit-normalized Cosine Distance on the unit hypersphere (EXP-06E/F specification)
and legacy Euclidean distance in standardized space.
"""

import os
import json
from typing import Dict, Any, List, Optional, Tuple
import numpy as np


class OODDetector:
    """
    Evaluates representation distance relative to training manifold centroids.
    Configured for unit-normalized Cosine Distance (EXP-06E/F).
    """
    def __init__(self, metadata_path: Optional[str] = None):
        if metadata_path is None:
            metadata_path = os.path.abspath(
                os.path.join(os.path.dirname(__file__), "../../models/ood_metadata.json")
            )
        self.metadata_path = metadata_path
        
        with open(self.metadata_path, "r") as f:
            self.meta = json.load(f)
            
        self.feature_dim: int = int(self.meta.get("feature_dim", 1536))
        self.classes: List[str] = self.meta["classes"]
        
        # Support both new config format and backward-compatible fields
        thresholds = self.meta.get("thresholds", {})
        if "tau_in_distribution" in thresholds:
            self.threshold_in: float = float(thresholds["tau_in_distribution"])
            self.threshold_out: float = float(thresholds["tau_out_of_distribution"])
        else:
            self.threshold_in = float(thresholds.get("in_distribution_max", 0.027))
            self.threshold_out = float(thresholds.get("out_of_distribution_min", 0.042))
            
        self.distance_metric: str = self.meta.get("distance_metric", "cosine_unit_sphere")
        self.percentiles = self.meta.get("training_percentiles", {})
        
        # Convert centroids to numpy arrays (class-specific)
        self.class_centroids: Dict[str, np.ndarray] = {
            cls_name: np.array(centroid, dtype=np.float32)
            for cls_name, centroid in self.meta["class_centroids"].items()
        }
        
        # Ensure class centroids are unit-normalized if using cosine metric
        if "cosine" in self.distance_metric:
            for cls_name in self.class_centroids:
                c_norm = float(np.linalg.norm(self.class_centroids[cls_name]))
                if c_norm > 1e-12:
                    self.class_centroids[cls_name] = self.class_centroids[cls_name] / c_norm
                    
        # Global centroid
        raw_global = np.array(self.meta.get("global_centroid", []), dtype=np.float32)
        if len(raw_global) == self.feature_dim:
            g_norm = float(np.linalg.norm(raw_global))
            self.global_centroid = raw_global / max(g_norm, 1e-12) if "cosine" in self.distance_metric else raw_global
        else:
            self.global_centroid = np.zeros(self.feature_dim, dtype=np.float32)

    def evaluate(self, feat: np.ndarray) -> Dict[str, Any]:
        """
        Evaluates a 1536-dim feature vector against the training manifold.
        
        Parameters:
            feat: Array of shape (1, 1536) or (1536,).
                  When using cosine distance, raw unscaled representation is passed.
            
        Returns:
            Dictionary with distance metrics, tier status, eligibility, and explanatory notes.
        """
        x = feat.ravel()
        
        # 1. Input Shape & Dimensionality Validation
        if len(x) != self.feature_dim:
            raise ValueError(f"Invalid embedding shape: Expected feature dimension {self.feature_dim}, got {len(x)}")
            
        # 2. Non-finite & Zero-norm Protection
        if not np.all(np.isfinite(x)):
            raise ValueError("Invalid embedding values: Representation vector contains NaN or Inf.")
            
        x_norm = float(np.linalg.norm(x))
        if x_norm < 1e-12:
            raise ValueError(f"Invalid embedding norm: Vector norm ({x_norm:.2e}) is near zero.")

        # 3. Distance Computation
        centroid_dists = {}
        
        if "cosine" in self.distance_metric:
            # Explicit Unit Normalization
            x_unit = x / x_norm
            
            # Distance to each class centroid: d_c = 1.0 - (x_unit · centroid_c)
            for cls_name, centroid_unit in self.class_centroids.items():
                dot_prod = float(np.dot(x_unit, centroid_unit))
                # Bound dot product numerically to [-1.0, 1.0]
                dot_prod = max(-1.0, min(1.0, dot_prod))
                dist = 1.0 - dot_prod
                centroid_dists[cls_name] = round(dist, 5)
                
            nearest_class = min(centroid_dists, key=centroid_dists.get)
            min_dist = float(centroid_dists[nearest_class])
            
            # Global centroid distance
            g_dot = float(np.dot(x_unit, self.global_centroid))
            g_dot = max(-1.0, min(1.0, g_dot))
            global_dist = round(1.0 - g_dot, 5)
            
        else:
            # Legacy Euclidean distance
            for cls_name, centroid in self.class_centroids.items():
                dist = float(np.linalg.norm(x - centroid))
                centroid_dists[cls_name] = round(dist, 2)
                
            nearest_class = min(centroid_dists, key=centroid_dists.get)
            min_dist = float(centroid_dists[nearest_class])
            global_dist = round(float(np.linalg.norm(x - self.global_centroid)), 2)

        # 4. Status & Abstention Tier Determination
        # Strict rules:
        # IN_DISTRIBUTION: d <= tau_in
        # UNCERTAIN: tau_in < d <= tau_out
        # OUT_OF_DISTRIBUTION: d > tau_out
        if min_dist <= self.threshold_in:
            status = "IN_DISTRIBUTION"
            eligibility = "ELIGIBLE"
            confidence_validity = "VALID"
        elif min_dist <= self.threshold_out:
            status = "UNCERTAIN"
            eligibility = "CAUTION_UNCERTAIN"
            confidence_validity = "QUESTIONABLE"
        else:
            status = "OUT_OF_DISTRIBUTION"
            eligibility = "INELIGIBLE_DOMAIN_MISMATCH"
            confidence_validity = "UNRELIABLE_SOFTMAX_ARTIFACT"

        # 5. Explanatory Diagnostic Notes
        notes = []
        if status == "OUT_OF_DISTRIBUTION":
            notes.append(
                f"Severe Acoustic Manifold Shift: Cosine distance to nearest training centroid is {min_dist:.4f} "
                f"(exceeds OOD threshold of {self.threshold_out:.4f})."
            )
            notes.append(
                "Prediction Suppressed: Audio falls outside the verified paralinguistic domain of this model. "
                "Softmax output does not represent emotional state and is withheld to prevent hallucination."
            )
            notes.append(
                "Domain Mismatch: Audio characteristics (e.g. continuous narration, non-lexical singing, environmental noise, "
                "or severe distortion) differ substantially from acted discrete utterances."
            )
        elif status == "UNCERTAIN":
            notes.append(
                f"Acoustically Borderline / Uncertain: Distance ({min_dist:.4f}) lies between in-distribution "
                f"threshold ({self.threshold_in:.4f}) and OOD limit ({self.threshold_out:.4f})."
            )
            notes.append(
                "Exercise Caution: Predictions may be affected by channel degradation (e.g. telephony bandpass), "
                "moderate acoustic noise, or room reverberation. Displayed for exploratory purposes only."
            )
        else:
            notes.append(
                f"Acoustically In-Distribution: Distance ({min_dist:.4f}) is within verified training manifold "
                f"(threshold <= {self.threshold_in:.4f})."
            )
            notes.append("Inference Eligible: All 8 affective state probabilities are calibrated and valid.")

        return {
            "status": status,
            "eligibility": eligibility,
            "confidence_validity": confidence_validity,
            "min_centroid_distance": min_dist,
            "nearest_centroid_class": nearest_class,
            "global_centroid_distance": global_dist,
            "threshold_in_distribution": self.threshold_in,
            "threshold_out_of_distribution": self.threshold_out,
            "distance_metric": self.distance_metric,
            "all_centroid_distances": centroid_dists,
            "notes": notes
        }
