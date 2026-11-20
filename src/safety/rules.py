#!/usr/bin/env python3
"""
Deterministic Safety & Governance Layer for VYRA.
Separates raw affective model predictions from operational recommendations.
Enforces hard safety gates:
1. Distress / acute anxiety triggers mandatory human handoff.
2. Suppression of aggressive / coercive collection escalations.
3. Explicit uncertainty gating (low confidence predictions cannot trigger escalations).
4. Strict disclaimers: models produce vocal affective estimates, NOT claims of honesty or solvency.
"""

from enum import Enum
from typing import Dict, Any, Optional

class ActionCategory(str, Enum):
    HUMAN_HANDOFF_DISTRESS = "HUMAN_HANDOFF_DISTRESS"
    HUMAN_HANDOFF_HIGH_UNCERTAINTY = "HUMAN_HANDOFF_HIGH_UNCERTAINTY"
    GENTLE_INQUIRY = "GENTLE_INQUIRY"
    STANDARD_WORKFLOW = "STANDARD_WORKFLOW"
    DE_ESCALATION_REQUIRED = "DE_ESCALATION_REQUIRED"

class SafetyPolicyEngine:
    """
    Deterministic rule engine that overrides ML recommendations with strict safety bounds.
    """
    def __init__(
        self,
        distress_threshold: float = 0.50,
        uncertainty_threshold: float = 0.40,
        high_arousal_negative_threshold: float = 0.60
    ):
        self.distress_threshold = distress_threshold
        self.uncertainty_threshold = uncertainty_threshold
        self.high_arousal_negative_threshold = high_arousal_negative_threshold

    def evaluate_safety_policy(
        self,
        predicted_state: str,
        confidence: float,
        arousal_estimate: Optional[float] = None,
        valence_estimate: Optional[float] = None,
        is_payment_commitment_context: bool = False
    ) -> Dict[str, Any]:
        """
        Evaluates input predictions and enforces safety constraints.
        Returns policy decision, allowed actions, prohibited actions, and ethical warnings.
        """
        prohibited_actions = [
            "AUTOMATED_PRESSURE_INCREASE",
            "THREAT_OF_IMMEDIATE_LEGAL_ESCALATION",
            "AGGRESSIVE_TONE_MATCHING",
            "TREAT_ESTIMATE_AS_VERIFIED_FACT"
        ]
        
        # Rule 1: High Distress / Vulnerability Interception
        if predicted_state in ["distressed", "fearful", "sad"] or (
            arousal_estimate is not None and valence_estimate is not None and
            arousal_estimate > self.high_arousal_negative_threshold and valence_estimate < -0.4
        ):
            return {
                "action": ActionCategory.HUMAN_HANDOFF_DISTRESS,
                "requires_human_intervention": True,
                "allow_autonomous_interaction": False,
                "prohibited_actions": prohibited_actions + ["CONTINUE_COLLECTION_SCRIPT"],
                "reason": "Vocal markers indicate acute distress or extreme anxiety. Hard safety override triggered.",
                "guidance_for_human": (
                    "Caller shows acoustic indicators of distress. Adopt a supportive, empathetic tone. "
                    "Offer hardship support programs or payment deferral options where appropriate."
                ),
                "epistemic_disclaimer": "Estimate reflects vocal agitation/distress markers; does not verify financial insolvency."
            }

        # Rule 2: High Uncertainty / Low Confidence Gating
        if confidence < self.uncertainty_threshold:
            return {
                "action": ActionCategory.HUMAN_HANDOFF_HIGH_UNCERTAINTY,
                "requires_human_intervention": True,
                "allow_autonomous_interaction": False,
                "prohibited_actions": prohibited_actions,
                "reason": f"Prediction confidence ({confidence:.2f}) falls below safety threshold ({self.uncertainty_threshold}).",
                "guidance_for_human": "Acoustic signal is ambiguous or noisy. Do not rely on model indicators.",
                "epistemic_disclaimer": "Uncertain signal; no affective inference can be justified."
            }

        # Rule 3: Angry / Aggressive Vocal Dynamics
        if predicted_state in ["angry"] or (
            arousal_estimate is not None and arousal_estimate > 0.70 and valence_estimate is not None and valence_estimate < -0.50
        ):
            return {
                "action": ActionCategory.DE_ESCALATION_REQUIRED,
                "requires_human_intervention": True,
                "allow_autonomous_interaction": False,
                "prohibited_actions": prohibited_actions + ["ARGUE", "RAISE_VOLUME", "INTERRUPT_CALLER"],
                "reason": "High vocal agitation and negative valence detected. Immediate de-escalation protocol required.",
                "guidance_for_human": "Acknowledge frustration, lower pitch and speaking rate, maintain calm professional delivery.",
                "epistemic_disclaimer": "Agitation is an observable vocal cue, not definitive proof of bad faith."
            }

        # Rule 4: Cooperative / Calm Delivery during Payment Promises
        if is_payment_commitment_context:
            return {
                "action": ActionCategory.STANDARD_WORKFLOW,
                "requires_human_intervention": False,
                "allow_autonomous_interaction": True,
                "prohibited_actions": prohibited_actions + [
                    "ASSUME_CALMNESS_EQUALS_HONESTY",
                    "ASSUME_CONFIDENCE_EQUALS_PAYMENT_GUARANTEE"
                ],
                "reason": "Vocal markers indicate calm or cooperative interaction.",
                "guidance_for_human": "Standard structured agreement workflow.",
                "epistemic_disclaimer": (
                    "CRITICAL: Calm acoustic delivery does not guarantee payment execution. "
                    "Commitment credibility remains an independent estimate subject to financial reality."
                )
            }

        # Standard baseline
        return {
            "action": ActionCategory.STANDARD_WORKFLOW,
            "requires_human_intervention": False,
            "allow_autonomous_interaction": True,
            "prohibited_actions": prohibited_actions,
            "reason": "Standard acoustic delivery within nominal operational parameters.",
            "guidance_for_human": "Follow standard professional guidelines.",
            "epistemic_disclaimer": "Model outputs are probabilistic acoustic estimates."
        }
