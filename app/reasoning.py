from __future__ import annotations

import re
from typing import Any

from app.config import settings


class ReasoningService:
    """
    Core decision-reasoning engine for NeuroDev.

    Responsibilities:
    - Compare new decisions with historical decisions.
    - Detect direct contradictions.
    - Identify potential conflicts.
    - Classify conflicts.
    - Calculate confidence.
    - Determine whether human intervention is required.
    - Build decision context for downstream agents.
    """

    def compare_decisions(
        self,
        new_decision: str,
        new_reason: str,
        previous_decision: str,
        previous_reason: str,
    ) -> dict[str, Any]:

        new_text = self._normalize(
            f"{new_decision} {new_reason}"
        )

        old_text = self._normalize(
            f"{previous_decision} {previous_reason}"
        )

        if not new_text or not old_text:
            return {
                "conflict_detected": False,
                "conflict_type": "insufficient_information",
                "similarity": 0.0,
                "same_decision": False,
            }

        similarity = self._text_similarity(
            new_text,
            old_text,
        )

        same_decision = (
            self._normalize(new_decision)
            == self._normalize(previous_decision)
        )

        if same_decision:
            conflict_detected = False
            conflict_type = "consistent"

        elif self._contains_contradiction(
            new_decision,
            previous_decision,
            new_reason,
            previous_reason,
        ):
            conflict_detected = True
            conflict_type = "direct_contradiction"

        elif similarity >= 0.25:
            conflict_detected = True
            conflict_type = "potential_conflict"

        else:
            conflict_detected = False
            conflict_type = "unrelated"

        return {
            "conflict_detected": conflict_detected,
            "conflict_type": conflict_type,
            "similarity": round(similarity, 3),
            "same_decision": same_decision,
        }

    # ============================================================
    # Contradiction Detection
    # ============================================================


    def _contains_contradiction(
        self,
        new_decision: str,
        previous_decision: str,
        new_reason: str = "",
        previous_reason: str = "",
    ) -> bool:

        new = self._normalize(
            f"{new_decision} {new_reason}"
        )
        old = self._normalize(
            f"{previous_decision} {previous_reason}"
        )

        # Match opposing actions as complete words.
        contradiction_pairs = [
            ("use", "avoid"),
            ("enable", "disable"),
            ("allow", "block"),
            ("add", "remove"),
            ("keep", "remove"),
            ("replace", "keep"),
            ("switch", "keep"),
        ]

        for first, second in contradiction_pairs:
            first_in_new = re.search(rf"\b{first}\b", new)
            second_in_new = re.search(rf"\b{second}\b", new)
            first_in_old = re.search(rf"\b{first}\b", old)
            second_in_old = re.search(rf"\b{second}\b", old)

            if (
                first_in_new and second_in_old
            ) or (
                second_in_new and first_in_old
            ):
                return True

        # Normalize technology aliases.
        aliases = {
            "postgres": "postgresql",
        }

        def canonicalize(text: str) -> str:
            for alias, canonical in aliases.items():
                text = re.sub(
                    rf"\b{alias}\b",
                    canonical,
                    text,
                )
            return text

        new = canonicalize(new)
        old = canonicalize(old)
        # Detect different technologies serving the same purpose.
        use_pattern = (
            r"\buse\s+"
            r"(postgresql|redis|mongodb|mysql|sqlite|memcached)\b"
        )

        new_use = re.search(use_pattern, new)
        old_use = re.search(use_pattern, old)

        purpose_words = {
            "storage",
            "database",
            "memory",
            "cache",
            "sessions",
            "session",
            "persistence",
            "persistent",
        }

        new_purposes = set(new.split()) & purpose_words
        old_purposes = set(old.split()) & purpose_words

        if (
            new_use
            and old_use
            and new_use.group(1) != old_use.group(1)
            and new_purposes.intersection(old_purposes)
        ):
            return True

        # Detect explicit replacement of a previously primary database.
        replacement = re.search(
            r"\b(?:replace|replacing|replaced|switch|switching|"
            r"migrate|migrating)\s+"
            r"(postgresql|redis|mongodb|mysql|sqlite|memcached)\s+"
            r"(?:with|by|to)\s+"
            r"(postgresql|redis|mongodb|mysql|sqlite|memcached)\b",
            new,
        )

        primary_storage_pattern = (
            r"\bprimary\b.{0,40}\b"
            r"(?:persistent|long.term|memory|database|storage|store)\b"
            r"|\b(?:persistent|long.term)\b.{0,40}\b"
            r"(?:primary|memory|database|storage|store)\b"
        )

        if replacement:
            old_technology, new_technology = replacement.groups()

            if (
                old_technology != new_technology
                and re.search(
                    rf"\b{re.escape(old_technology)}\b",
                    old,
                )
                and re.search(primary_storage_pattern, old)
            ):
                return True

        # Compare technologies assigned to the same storage role.
        technologies = (
            "postgresql",
            "redis",
            "mongodb",
            "mysql",
            "sqlite",
            "memcached",
        )
        roles = (
            "primary persistent memory store",
            "primary persistent memory database",
            "primary persistent database",
            "primary database",
            "primary storage",
            "persistent memory store",
            "persistent memory database",
            "long term memory store",
            "long term storage",
            "short term memory",
            "session memory",
            "session cache",
        )

        def extract_role(text: str) -> tuple[str, str] | None:
            for role in roles:
                role_pattern = re.escape(role)

                for technology in technologies:
                    patterns = (
                        rf"\b{technology}\b\s+"
                        rf"(?:is|will be|serves as|acts as)\s+"
                        rf"(?:the\s+)?{role_pattern}\b",

                        rf"\b{role_pattern}\b\s+"
                        rf"(?:is|will be)\s+"
                        rf"(?:handled by|stored in|provided by)\s+"
                        rf"\b{technology}\b",
                    )

                    if any(
                        re.search(pattern, text)
                        for pattern in patterns
                    ):
                        return technology, role

            return None

        new_role = extract_role(new)
        old_role = extract_role(old)

        return bool(
            new_role
            and old_role
            and new_role[1] == old_role[1]
            and new_role[0] != old_role[0]
        )


    # ============================================================
    # Confidence Calculation
    # ============================================================


    def calculate_confidence(
        self,
        similarity: float,
        source: str = "developer",
        previous_confidence: float = 1.0,
    ) -> float:

        source_weights = {
            "developer": 1.0,
            "user": 1.0,
            "system": 0.9,
            "agent": 0.8,
            "inferred": 0.6,
        }

        source_weight = source_weights.get(
            source.lower(),
            0.7,
        )

        # Confidence represents the reliability of the
        # historical decision, not just textual similarity.
        confidence = (
            previous_confidence * 0.8
            + source_weight * 0.2
        )

        return round(
            max(0.0, min(1.0, confidence)),
            3,
        )


    # ============================================================
    # Conflict Evaluation
    # ============================================================

    def evaluate_conflict(
        self,
        comparison: dict[str, Any],
        previous_confidence: float = 1.0,
    ) -> dict[str, Any]:

        conflict_detected = comparison.get(
            "conflict_detected",
            False,
        )

        conflict_type = comparison.get(
            "conflict_type",
            "unrelated",
        )

        if not conflict_detected:
            return {
                "requires_user_decision": False,
                "severity": "none",
                "reason": "No conflict detected.",
            }

        if conflict_type == "direct_contradiction":
            severity = "high"

        elif conflict_type == "potential_conflict":
            severity = "medium"

        else:
            severity = "low"

        requires_user_decision = (
            severity in ("high", "medium")
            and previous_confidence
            >= settings.CONFIDENCE_THRESHOLD
        )

        return {
            "requires_user_decision": requires_user_decision,
            "severity": severity,
            "reason": (
                "A conflicting historical decision exists."
                if requires_user_decision
                else "Conflict confidence is insufficient."
            ),
        }

    # ============================================================
    # Decision Context
    # ============================================================

    def build_decision_context(
        self,
        new_decision: str,
        new_reason: str,
        previous_decision: str,
        previous_reason: str,
        previous_confidence: float = 1.0,
    ) -> dict[str, Any]:

        comparison = self.compare_decisions(
            new_decision=new_decision,
            new_reason=new_reason,
            previous_decision=previous_decision,
            previous_reason=previous_reason,
        )

        evaluation = self.evaluate_conflict(
            comparison=comparison,
            previous_confidence=previous_confidence,
        )

        confidence = self.calculate_confidence(
            similarity=comparison["similarity"],
            previous_confidence=previous_confidence,
        )

        return {
            **comparison,
            **evaluation,
            "confidence": confidence,
            "new_decision": new_decision,
            "previous_decision": previous_decision,
        }

    # ============================================================
    # Decision Resolution
    # ============================================================

    def resolve_decision(
        self,
        user_decision: str,
        new_decision: str,
        previous_decision: str,
        reason: str = "",
    ) -> dict[str, Any]:

        if not isinstance(user_decision, str):
            raise ValueError("Decision must be a valid string.")

        user_decision = user_decision.strip().lower()

        if user_decision not in {"accept_new", "keep_previous"}:
            raise ValueError(
                "Decision must be 'accept_new' or 'keep_previous'."
            )

        final_decision = (
            new_decision
            if user_decision == "accept_new"
            else previous_decision
        )

        if not isinstance(final_decision, str) or not final_decision.strip():
            raise ValueError("Selected decision cannot be empty.")

        return {
            "resolved": True,
            "user_decision": user_decision,
            "final_decision": final_decision,
            "reason": reason,
        }

    # ============================================================
    # Text Utilities
    # ============================================================

    def _normalize(self, text: str) -> str:

        if not text:
            return ""

        text = text.lower().strip()
        text = re.sub(r"[^a-z0-9\s]", " ", text)
        text = re.sub(r"\s+", " ", text)

        return text

    def _text_similarity(
        self,
        text_a: str,
        text_b: str,
    ) -> float:

        words_a = set(text_a.split())
        words_b = set(text_b.split())

        if not words_a or not words_b:
            return 0.0

        intersection = words_a.intersection(words_b)
        union = words_a.union(words_b)

        return len(intersection) / len(union)


reasoning_service = ReasoningService()
