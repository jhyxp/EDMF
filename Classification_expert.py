import numpy as np


# ==================== Classification expert ====================

def normalize_evidence(evidence):
    """
    Normalized calculation of BPA
    """
    total_mass = sum(evidence.values())
    if total_mass == 0:
        num_propositions = len(evidence)
        return {prop: 1.0 / num_propositions for prop in evidence}
    return {prop: mass / total_mass for prop, mass in evidence.items()}

def get_intersection(prop1, prop2):
    if prop1 == prop2:
        return prop1
    else:
        return None


def Dempster_Shafer(m1, m2):
    """
    Dempster-Shafer evidence theory
    """
    propositions = set(m1.keys()) | set(m2.keys())
    fused_bpa = {}
    K = 0.0

    for prop1, mass1 in m1.items():
        for prop2, mass2 in m2.items():
            intersection = get_intersection(prop1, prop2)
            mass_product = mass1 * mass2

            if intersection is None:
                K += mass_product
            else:
                fused_bpa[intersection] = fused_bpa.get(intersection, 0.0) + mass_product

    normalization_factor = 1.0 - K

    if normalization_factor <= 1e-6:
        return {prop: 1.0 / len(propositions) for prop in propositions}, K

    for prop in fused_bpa:
        fused_bpa[prop] /= normalization_factor

    return fused_bpa, K


def coefficient_of_variation(evidence):
    """
    Coefficient of Variation, CV
    """
    masses = list(evidence.values())

    if len(masses) < 2:
        return 0.0

    mean_val = np.mean(masses)
    std_dev = np.std(masses)

    if mean_val == 0:
        return 0.0
    else:
        return std_dev / mean_val


def automatic_cv_weight_assignment(evidence_sources):
    """
    Args:
        evidence_sources: List of evidence sources, where each evidence source is a BPA dictionary

    Returns:
        normalized_weights: WeightS list
        cv_list: The CV value of the evidence source
        Original_weights: Original weight list
    """
    n = len(evidence_sources)
    cv_list = []
    original_weights = []

    for i, evidence in enumerate(evidence_sources):
        cv = coefficient_of_variation(evidence)
        cv_list.append(cv)
        original_weights.append(cv)

    total_raw_weight = sum(original_weights)
    if total_raw_weight > 0:
        normalized_weights = [w / total_raw_weight for w in original_weights]
    else:
        normalized_weights = [1.0 / n] * n

    return normalized_weights, cv_list, original_weights


def weighted_evidence(evidence_sources, weights):
    all_propositions = set()
    for evidence in evidence_sources:
        all_propositions.update(evidence.keys())

    avg_evidence = {}
    for prop in all_propositions:
        avg_mass = 0.0
        for i, evidence in enumerate(evidence_sources):
            avg_mass += weights[i] * evidence.get(prop, 0.0)
        avg_evidence[prop] = avg_mass

    return avg_evidence


def d_s_fusion_cv_based(evidence_sources):
    normalized_evidence = [normalize_evidence(evidence) for evidence in evidence_sources]

    weights, cvs, raw_weights = automatic_cv_weight_assignment(normalized_evidence)

    avg_evidence = weighted_evidence(normalized_evidence, weights)
    avg_evidence = normalize_evidence(avg_evidence)

    n_sources = len(evidence_sources)
    current_result = avg_evidence

    for j in range(n_sources - 1):
        current_result, K = Dempster_Shafer(current_result, avg_evidence)
        current_result = normalize_evidence(current_result)

    return current_result, weights, cvs
