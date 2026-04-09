from __future__ import annotations

from typing import Dict, List


def root_cause_analysis(disease_risks: Dict[str, Dict[str, object]]) -> List[Dict[str, object]]:
    contributors: List[Dict[str, object]] = []
    for disease, result in disease_risks.items():
        score = float(result.get("risk_score", 0))
        severity_boost = 15 if result.get("risk_label") == "HIGH" else 8
        for factor in result.get("factors", [])[:2]:
            contributors.append(
                {
                    "factor": f"{factor} ({disease})",
                    "impact": min(95, round((score / 30.0) * 70 + severity_boost, 1)),
                }
            )
    contributors.sort(key=lambda x: x["impact"], reverse=True)
    return contributors[:6]


def early_warning_signal(disease_risks: Dict[str, Dict[str, object]]) -> str:
    high_count = sum(1 for v in disease_risks.values() if v.get("risk_label") == "HIGH")
    moderate_count = sum(1 for v in disease_risks.values() if v.get("risk_label") == "MODERATE")
    if high_count >= 2:
        return "High early-warning signal: multi-disease risk escalation detected."
    if high_count == 1 or moderate_count >= 3:
        return "Moderate early-warning signal: monitor trends and repeat testing."
    return "Low early-warning signal: maintain preventive care and periodic checks."


def ai_doctor_insight(disease_risks: Dict[str, Dict[str, object]]) -> str:
    high = [k for k, v in disease_risks.items() if v.get("risk_label") == "HIGH"]
    moderate = [k for k, v in disease_risks.items() if v.get("risk_label") == "MODERATE"]
    if high:
        return (
            f"Primary concern areas are {', '.join(high)}. Clinical follow-up is recommended, "
            "with focus on stress modulation, cycle tracking, and endocrine profile monitoring."
        )
    if moderate:
        return (
            f"Moderate pattern observed in {', '.join(moderate)}. Preventive lifestyle and "
            "repeat lab markers in 6-12 weeks are advised."
        )
    return "Current profile appears stable with low risk trend; continue routine monitoring."
