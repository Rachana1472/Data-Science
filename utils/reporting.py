from __future__ import annotations

from typing import Dict

from utils.intelligence import ai_doctor_insight, early_warning_signal, root_cause_analysis


def generate_report(patient: Dict[str, object]) -> Dict[str, object]:
    disease_risks = patient.get("disease_risks", {})
    contributors = root_cause_analysis(disease_risks)
    warning = early_warning_signal(disease_risks)
    insight = ai_doctor_insight(disease_risks)

    recommendations = [
        "Millet-forward diet plan with low glycemic meals 4-5 days/week.",
        "Sleep regularity target: 7.5+ hours with fixed sleep/wake schedule.",
        "Stress reduction protocol: 20 min daily breathing/yoga + weekly walk goals.",
        "Track cycle, symptoms, and follow-up endocrine markers in 6-8 weeks.",
    ]

    return {
        "hsi": round(float(patient.get("hormonal_stability_index", 50.0)), 2),
        "cycle_irregularity": round(float(patient.get("cycle_irregularity", 20.0)), 2),
        "risk_overview": disease_risks,
        "contributors": contributors,
        "early_warning": warning,
        "ai_insight": insight,
        "recommendations": recommendations,
    }
