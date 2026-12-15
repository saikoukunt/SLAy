from typing import Any

import numpy as np
from numpy.typing import NDArray
from spikeinterface.core import SortingAnalyzer
from tqdm import tqdm

from .algorithm import _compute_slay_metrics, find_merges
from .artificial_splits import make_artificial_splits
from .autoencoder import (
    AE,
    train_autoencoder,
)
from .metrics import (
    compute_final_metric,
)


def autoselect_merge_parameters(
    sorting_analyzer: SortingAnalyzer,
    splitting_probability,
    similarity_type: str = "autoencoder",
    autoencoder_architecture: type = AE,
    autoencoder_params: dict[str, Any] = {
        "num_channels": 8,
    },
    model_path: str = None,
    similarity_threshold: float = 0.4,
    correlogram_params: dict[str, Any] = None,
    maximum_contamination: float = 0.15,
    parameter_combinations: NDArray[np.floating] = None,
    random_seed=0,
):
    """
    Automatically select merge parameters by optimizing on artificially split units.

    Creates artificial splits of the input data, computes SLAy metrics on the split
    analyzer, then sweeps over a grid of parameter combinations to find the setting
    that best balances the fraction of units merged against the recall of true splits.
    The selected parameters are the Pareto-optimal point with maximum perpendicular
    distance from the y=x diagonal on the percent-merged vs. recall curve.

    Parameters
    ----------
    sorting_analyzer : SortingAnalyzer
        The sorting analyzer containing the units to use for parameter selection.
        Must have the "noise_levels" extension, and when similarity_type="autoencoder",
        meet the requirements of `compute_slay_merges` (sparse, with "waveforms").
    splitting_probability : float
        Total fraction of units to artificially split for parameter evaluation.
    similarity_type : str, default: "autoencoder"
        Method for computing similarity: "autoencoder" or "l2".
    autoencoder_architecture : type, default: AE
        The autoencoder architecture class to instantiate and train.
        Only used when similarity_type="autoencoder".
    autoencoder_params : dict[str, Any], default: {"num_channels": 8}
        Spike snippet parameters: "num_channels" (channels per snippet, required),
        "ms_before", and "ms_after". Only used when similarity_type="autoencoder".
    model_path : str or None, default: None
        Path to a saved autoencoder model. If the file exists it is loaded; otherwise a
        new autoencoder is trained on the split analyzer and saved there.
        Only used when similarity_type="autoencoder".
    similarity_threshold : float, default: 0.4
        Minimum similarity threshold for considering unit pairs as merge candidates.
    correlogram_params : dict[str, Any], default: None
        Parameters for computing cross-correlograms, passed to SpikeInterface. Required
        if the SortingAnalyzer does not have the correlograms extension.
    maximum_contamination : float, default: 0.15
        Maximum acceptable contamination threshold for refractory period violations.
    parameter_combinations : list[dict] or None, default: None
        Pre-defined parameter combinations to evaluate. If None, generates a default
        grid over k1, k2, and merge_threshold values. Modified in place.
    random_seed : int, default: 0
        Random seed for reproducibility of artificial splits.

    Returns
    -------
    autoselected_parameters : dict[str, float]
        The selected parameter combination with keys "k1", "k2", and "merge_threshold".
    parameter_combinations : list[dict[str, float]]
        All evaluated parameter combinations, each augmented with "percent_merged"
        and "recall" from the artificial split evaluation.
    split_analyzer : SortingAnalyzer
        The sorting analyzer with artificial splits applied.
    split_ids : dict[unit_id, list[unit_id]]
        Maps each original unit ID to the two new unit IDs created by its split.
    split_types : dict[unit_id, str]
        Maps each original unit ID to the split strategy used
        ("burst", "amplitude", "drift", or "random").
    """
    # compute metric for an analyzer with artificial splits
    split_analyzer, split_ids, split_types = make_artificial_splits(
        sorting_analyzer, splitting_probability, random_seed=random_seed
    )

    similarity, ccg_metric, refractory_penalty = _compute_slay_metrics(
        split_analyzer,
        autoencoder_params,
        autoencoder_architecture,
        train_autoencoder,
        similarity_threshold,
        False,
        model_path,
        correlogram_params,
        maximum_contamination,
        similarity_type,
    )

    parameter_combinations, percents_merged, recalls = compute_parameter_performances(
        parameter_combinations,
        split_analyzer,
        list(split_ids.values()),
        list(split_types.values()),
        similarity,
        ccg_metric,
        refractory_penalty,
    )
    pareto_indices = get_pareto_frontier(percents_merged, recalls)

    autoselected_parameters = get_best_parameters(
        [parameter_combinations[i] for i in pareto_indices],
        percents_merged[pareto_indices],
        recalls[pareto_indices],
    )
    if autoselected_parameters is None:
        autoselected_parameters = parameter_combinations[
            pareto_indices[0]
        ]  # parameter combinations are ordered from most to least conservative. pick most conservative parameters if we can't distinguish by artificial split performance
    autoselected_parameters.pop("percent_merged", None)
    autoselected_parameters.pop("recall", None)

    return (
        autoselected_parameters,
        parameter_combinations,
        split_analyzer,
        split_ids,
        split_types,
    )


def compute_parameter_performances(
    parameter_combinations,
    split_analyzer,
    split_pairs,
    splits,
    similarity,
    ccg_metric,
    refractory_penalty,
):
    """Evaluate each parameter combination on artificial splits and return percent-merged and recall for each."""
    if parameter_combinations is None:
        parameter_combinations = generate_parameter_combinations()

    for i, parameters in enumerate(
        tqdm(parameter_combinations, desc="Sweeping parameters")
    ):
        final_metric = compute_final_metric(
            similarity, ccg_metric, refractory_penalty, parameters
        )
        merges = find_merges(
            split_analyzer, final_metric, parameters["merge_threshold"]
        )
        percent_merged, recall, _ = evaluate_merge_predictions(
            merges, split_pairs, splits, len(split_analyzer.unit_ids)
        )

        parameter_combinations[i]["percent_merged"] = percent_merged
        parameter_combinations[i]["recall"] = recall

    percents_merged = np.array(
        [combo["percent_merged"] for combo in parameter_combinations]
    )
    recalls = np.array([combo["recall"] for combo in parameter_combinations])

    return parameter_combinations, percents_merged, recalls


def evaluate_merge_predictions(predicted_merges, true_splits, split_types, num_units):
    """Compute percent of units merged and recall of true artificial splits for a set of predicted merges."""
    merge_partners = {}
    for merge in predicted_merges:
        for unit_id in merge:
            merge_partners[unit_id] = [
                partner_id for partner_id in merge if partner_id != unit_id
            ]
    num_tp = 0
    split_type_options, split_type_counts = np.unique(split_types, return_counts=True)
    recall_by_split_type = {split_type: 0 for split_type in split_type_options}

    for pair, split_type in zip(true_splits, split_types):
        if pair[0] not in merge_partners or pair[1] not in merge_partners[pair[0]]:
            pass
        else:
            num_tp += 1
            recall_by_split_type[split_type] += 1

    percent_merged = sum([len(merge) for merge in predicted_merges]) / num_units
    recall = num_tp / len(true_splits)
    recall_by_split_type = {
        split_type: recall_by_split_type[split_type] / count
        for split_type, count in zip(split_type_options, split_type_counts)
    }

    return percent_merged, recall, recall_by_split_type


def generate_parameter_combinations(
    k1_values=np.arange(0.25, 0.55, 0.05),
    k2_values=[1],
    merge_threshold_values=np.arange(0.0, 0.75, 0.05),
):
    """Generate a grid of all (k1, k2, merge_threshold) parameter combinations."""
    parameter_combinations = []
    for k1 in k1_values:
        for k2 in k2_values:
            for merge_threshold in merge_threshold_values:
                parameter_combinations.append(
                    {"k1": k1, "k2": k2, "merge_threshold": merge_threshold}
                )

    return parameter_combinations


def get_pareto_frontier(percents_merged, recalls):
    """Return indices of Pareto-optimal parameter combinations (highest recall for a given percent merged)."""
    num_combinations = recalls.shape[0]
    is_pareto = np.ones(num_combinations, dtype=bool)

    for i in range(num_combinations):
        for j in range(num_combinations):
            if recalls[j] >= recalls[i] and percents_merged[j] < percents_merged[i]:
                is_pareto[i] = False
                break
    pareto_indices = np.argwhere(is_pareto).flatten()

    return pareto_indices


def get_best_parameters(parameter_combinations, percents_merged, recalls):
    """Return the Pareto-optimal parameter combination with maximum perpendicular distance from the y=x diagonal on the percent-merged vs. recall curve."""
    p1 = np.array([0, 0])
    p2 = np.array([1, 1])
    line = p2 - p1

    max_distance = 0
    best_parameters = None
    for parameters, x, y in zip(parameter_combinations, percents_merged, recalls):
        p = np.array([x, y])
        v = p1 - p
        cross = abs(line[0] * v[1] - line[1] * v[0])
        d = cross / np.linalg.norm(line)

        if d > max_distance:
            max_distance = d
            best_parameters = parameters

    return best_parameters
