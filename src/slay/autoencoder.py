import warnings
from typing import Any

import numpy as np
import scipy.spatial.distance as dist
import torch
import torch.nn as nn
from numpy.typing import NDArray
from sklearn.model_selection import train_test_split
from spikeinterface.core import SortingAnalyzer
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from tqdm import tqdm

from .utils import get_closest_channels


def extract_spike_snippets(
    sorting_analyzer: SortingAnalyzer,
    num_samples_before: int,
    num_samples_after: int,
    num_samples_total: int,
    num_channels_in_snippet: int,
) -> tuple[torch.Tensor, NDArray[np.int_]]:
    """
    Extracts spike snippets from a SpikeInterface SortingAnalyzer for training
    an autoencoder that learns waveform shape features.

    For each unit, the num_channels_in_snippet channels closest to the
    unit's template peak channel are ordered by distance, with the peak channel first.
    This removes info about the absolute position of the spikes, so the autoencoder can
    focus only on waveform shape.

    Snippets are cropped from the "waveforms" extension around the spike peak.

    Args:
        sorting_analyzer (SortingAnalyzer): A sparse SpikeInterface SortingAnalyzer.
            Must have the "templates", "random_spikes" and "waveforms" extensions
            computed. Units whose sparsity has fewer than
            num_channels_in_snippet channels are skipped with a warning.
        num_samples_before (int): Number of samples before the spike peak.
        num_samples_after (int): Number of samples after the spike peak.
        num_samples_total (int): Total number of samples per snippet (unused).
        num_channels_in_snippet (int): Number of channels in each snippet.

    Returns:
        spikes (torch.Tensor): Flattened spike snippets with shape
            (# snippets, # timepoints * # channels). This Tensor lives on the GPU
            if available.
        spike_labels (NDArray): Unit indices (positions in sorting_analyzer.unit_ids)
            of spike snippets with shape (# snippets).
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    templates_ext = sorting_analyzer.get_extension("templates")
    random_spikes_ext = sorting_analyzer.get_extension("random_spikes")
    waveforms_ext = sorting_analyzer.get_extension("waveforms")

    if templates_ext is None:
        raise ValueError("SortingAnalyzer must have 'templates' extension computed.")
    if random_spikes_ext is None:
        raise ValueError(
            "SortingAnalyzer must have 'random_spikes' extension computed."
        )
    if waveforms_ext is None:
        raise ValueError("SortingAnalyzer must have 'waveforms' extension computed.")

    if sorting_analyzer.sparsity is None:
        raise ValueError("SortingAnalyzer must be sparse (sparse=True).")

    peak_chans = sorting_analyzer.get_main_channels(outputs="index", with_dict=True)
    channel_locations = sorting_analyzer.get_channel_locations()
    sampling_frequency = sorting_analyzer.sampling_frequency
    spike_time_idx = round(
        waveforms_ext.params["ms_before"] * sampling_frequency / 1000
    )

    spikes = []
    spike_labels = []
    skipped_units = []
    for unit_idx, unit_id in enumerate(
        tqdm(sorting_analyzer.unit_ids, desc="Extracting snippets")
    ):
        sparse_channels = sorting_analyzer.sparsity.unit_id_to_channel_indices[unit_id]
        if len(sparse_channels) < num_channels_in_snippet:
            skipped_units.append(unit_id)
            continue

        idx = get_closest_channels(
            channel_locations[sparse_channels],
            np.flatnonzero(sparse_channels == peak_chans[unit_id])[0],
            num_channels_in_snippet,
        )

        snippets = waveforms_ext.get_waveforms_one_unit(unit_id)
        snippets = snippets[
            :,
            spike_time_idx - num_samples_before : spike_time_idx + num_samples_after,
            idx,
        ]
        spikes.append(snippets)
        spike_labels.append(np.array([unit_idx] * snippets.shape[0]))

    if not spikes:
        raise ValueError(
            f"SortingAnalyzer sparsity has fewer than {num_channels_in_snippet} channels for every unit. Lower num_channels in the autoencoder_params dict or recreate SortingAnalyzer with method='closest_channels', num_channels={num_channels_in_snippet}."
        )

    if skipped_units:
        warnings.warn(
            f"Skipping {len(skipped_units)} units that have fewer than {num_channels_in_snippet} channels in the SortingAnalyzer sparsity: {skipped_units}. To include them, lower num_channels in the autoencoder_params dict or recreate SortingAnalyzer with method='closest_channels', num_channels={num_channels_in_snippet}."
        )

    spikes = np.concatenate(spikes)
    spikes = spikes.reshape(spikes.shape[0], -1)
    spike_labels = np.concatenate(spike_labels)
    return torch.Tensor(spikes).to(device), spike_labels


class SpikeDataset(Dataset):
    """
    A Dataset class to hold spike snippets.

    Attributes:
        spikes (torch.Tensor): Spike snippets.
        labels (NDArray): Cluster ids for each snippet.
        transform (function, optional): Transform to apply to snippets.
        target_transform (function, optional): Transform to apply to labels.
    """

    def __init__(
        self,
        spikes: torch.Tensor,
        labels: NDArray[np.int_],
        transform=None,
        target_transform=None,
    ) -> None:
        self.spikes: torch.Tensor = spikes
        self.labels: NDArray[np.int_] = labels
        self.transform = transform
        self.target_transform = target_transform

    def __len__(self) -> int:
        return self.spikes.shape[0]

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int, int]:
        spk: torch.Tensor = self.spikes[idx]
        label: int = self.labels[idx]
        if self.transform:
            spk = self.transform(spk)
        if self.target_transform:
            label = self.target_transform(label)
        return spk, label, idx


class AE(nn.Module):
    """
    Fully connected autoencoder for learning spike waveform shape features.

    Consists of a three-layer encoder that maps flattened multi-channel spike
    snippets to a low-dimensional latent space, and a symmetric decoder that
    reconstructs the input. All hidden layers use GELU activations.

    Args:
        zDim (int): Dimensionality of the latent space. Defaults to 15.
        num_chan (int): Number of channels in each spike snippet. Defaults to 8.
        num_samples (int): Number of time samples in each spike snippet. Defaults to 40.
        n_units_l1 (int): Number of units in the first hidden layer of the encoder
            (and last of the decoder). Defaults to 600.
        n_units_l2 (int): Number of units in the second hidden layer of the encoder
            (and second-to-last of the decoder). Defaults to 300.
    """

    def __init__(
        self,
        zDim: int = 15,
        num_chan: int = 8,
        num_samples: int = 40,
        n_units_l1: int = 600,
        n_units_l2: int = 300,
    ):
        super(AE, self).__init__()
        self.encoder = nn.Sequential()
        self.decoder = nn.Sequential()

        self.encoder.append(nn.Linear(num_chan * num_samples, n_units_l1))
        self.encoder.append(nn.GELU())
        self.encoder.append(nn.Linear(n_units_l1, n_units_l2))
        self.encoder.append(nn.GELU())
        self.encoder.append(nn.Linear(n_units_l2, zDim))
        self.encoder.append(nn.GELU())

        self.decoder.append(nn.Linear(zDim, n_units_l2))
        self.decoder.append(nn.GELU())
        self.decoder.append(nn.Linear(n_units_l2, n_units_l1))
        self.decoder.append(nn.GELU())
        self.decoder.append(nn.Linear(n_units_l1, num_chan * num_samples))

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(z)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z: torch.Tensor = self.encode(x)
        out: torch.Tensor = self.decode(z)

        return out, z


def train_autoencoder(
    spikes: torch.Tensor,
    cl_ids: NDArray[np.int_],
    model: nn.Module,
    num_epochs: int = 25,
    lr: float = 1e-4,
    batch_size: int = 128,
    return_inds=False,
    verbose=True,
):
    """
    Trains the given autoencoder on spike snippets.

    Args:
        spikes (torch.Tensor): Spike snippets with shape (n_spikes, num_samples * num_chan).
        cl_ids (NDArray): Cluster IDs for each spike snippet, used for stratified
            train/test splitting and balanced batch sampling.
        model (nn.Module): Autoencoder model to train (modified in-place).
        num_epochs (int): Number of training epochs. Defaults to 25.
        lr (float): Adam optimizer learning rate. Defaults to 1e-4.
        batch_size (int): Number of spikes per training batch. Defaults to 128.
        return_inds (bool): If True, also returns test set indices. Defaults to False.
        verbose (bool): If True, prints per-epoch train/test MSE. Defaults to True.

    Returns:
        model (nn.Module): The trained autoencoder.
        spk_data (SpikeDataset): The training split (80%) of the spike snippets.
        test_indices (NDArray): Indices of the test set in spikes. Only returned
            if return_inds=True.
    """
    device, spk_data, train_indices, test_indices, train_loader, test_loader = (
        _create_dataloaders(spikes, cl_ids, batch_size)
    )

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    for epoch in tqdm(range(num_epochs), desc="Epoch"):
        model.train()
        running_mse = 0

        for spks, _, _ in tqdm(train_loader, desc="Training", leave=False):
            spks = spks.to(device)

            out, z_batch = model(spks)
            loss = torch.nn.functional.mse_loss(out, spks)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            running_mse += loss.item()

        average_mse = running_mse / len(train_loader)

        model.eval()
        running_test_mse = 0
        with torch.no_grad():
            for spks, _, _ in tqdm(test_loader, desc="Testing", leave=False):
                spks = spks.to(device)

                out, _ = model(spks)
                mse = torch.nn.functional.mse_loss(out, spks)
                running_test_mse += mse.item()

        average_test_mse = running_test_mse / len(test_loader)
        if verbose:
            tqdm.write(
                f"Epoch {epoch + 1:2d}/{num_epochs} | Train MSE: {average_mse:.4f} | Test MSE: {average_test_mse:.4f}"
            )

    if return_inds:
        return model, spk_data, test_indices
    else:
        return model, spk_data


def compute_autoencoder_similarity(
    sorting_analyzer: SortingAnalyzer,
    autoencoder: nn.Module,
    autoencoder_params: dict[str, Any] = {
        "num_channels": 8,
    },
    spike_dataset: SpikeDataset = None,
    zDim: int = 15,
) -> NDArray[np.float64]:
    """
    Calculates autoencoder-based unit similarity using latent space representations.

    Encodes spike snippets into a latent space and computes per-unit centroid
    distances. Similarity is exp(-d / (2 * (spread_i + spread_j))), where d is
    the Euclidean distance between unit centroids and spread is the mean distance
    of each unit's spikes from its centroid. This normalizes by the combined
    within-cluster spread so that pairs separated by one combined spread unit
    receive ~0.6 similarity. Pairs with mismatched amplitude decay across channels
    are penalized by the geometric mean of their cross-decay ratios.

    Args:
        sorting_analyzer (SortingAnalyzer): SpikeInterface SortingAnalyzer. Must have
            the 'templates' extension computed (plus the extensions required by
            extract_spike_snippets if spike_dataset is None).
        autoencoder (nn.Module): Trained autoencoder model.
        autoencoder_params (dict): Autoencoder configuration, only used to extract
            snippets when spike_dataset is None: "num_channels" (required),
            "ms_before" and "ms_after" (optional). Defaults to {"num_channels": 8}.
        spike_dataset (SpikeDataset, optional): Pre-extracted spike dataset whose
            labels are unit indices. If None, snippets are extracted from the
            sorting_analyzer. Defaults to None.
        zDim (int, optional): Latent dimensionality of the autoencoder. Defaults to 15.

    Returns:
        ae_sim (NDArray): Pairwise similarity matrix with shape (n_units, n_units).
            Values near 1 indicate high similarity; diagonal is 0.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if spike_dataset is None:
        spike_snippets, unit_ids = extract_spike_snippets(
            sorting_analyzer,
            *compute_snippet_size(sorting_analyzer, autoencoder_params),
        )
        spike_dataset = SpikeDataset(spike_snippets, unit_ids)

    # Get templates and peak channels from sorting analyzer
    templates_ext = sorting_analyzer.get_extension("templates")
    if templates_ext is None:
        raise ValueError("SortingAnalyzer must have 'templates' extension computed.")

    templates = templates_ext.get_templates()
    unit_ids = sorting_analyzer.unit_ids
    n_units = len(unit_ids)

    peak_chans = sorting_analyzer.get_main_channels(outputs="index", with_dict=True)

    # Calculate latent representations of spikes
    dataloader = DataLoader(spike_dataset, batch_size=128)
    spike_latents = np.zeros((len(spike_dataset), zDim))
    spike_labels = np.zeros(len(spike_dataset), dtype="int32")
    loss_fn = nn.MSELoss()

    autoencoder.eval()
    loss = 0
    with torch.no_grad():
        for idx, data in enumerate(
            tqdm(dataloader, desc="Calculating latent representations")
        ):
            spikes, labels, idx = data[0].to(device), data[1].to(device), data[2]

            # convert idx to numpy to handle edge case where batch size = 1
            idx = (
                idx.cpu().numpy() if isinstance(idx, torch.Tensor) else np.asarray(idx)
            )

            reconstructions, _ = autoencoder(spikes)
            loss += loss_fn(spikes, reconstructions).item()

            batch_latents = autoencoder.encode(spikes)
            spike_latents[idx] = batch_latents.cpu().detach().numpy()
            spike_labels[idx] = labels.cpu().detach().numpy()

    tqdm.write(f"\nAverage Loss: {loss / len(dataloader):.4f}")

    # Calculate cluster centroids (mean latent representation for each unit)
    unit_centroids = np.zeros((n_units, zDim))
    unit_spreads = np.zeros(n_units)
    has_spikes = np.zeros(n_units, dtype=bool)
    for unit_idx in range(n_units):
        unit_mask = spike_labels == unit_idx
        if np.any(unit_mask):
            has_spikes[unit_idx] = True
            unit_centroids[unit_idx] = np.mean(spike_latents[unit_mask], axis=0)
            diffs = spike_latents[unit_mask] - unit_centroids[unit_idx]
            unit_spreads[unit_idx] = np.mean(np.sqrt(np.sum(diffs**2, axis=1)))

    # Calculate pairwise euclidean distances between unit centroids
    centroid_distances = dist.squareform(dist.pdist(unit_centroids, "euclidean"))

    # Calculate similarity -- ref_dist is scaled to 0.6 similarity
    ref_dists = unit_spreads[:, None] + unit_spreads[None, :]
    with np.errstate(divide="ignore", invalid="ignore"):
        autoencoder_similarity = np.exp(-centroid_distances / (2 * ref_dists))

    # Zero out similarity for units without spikes (e.g. skipped during snippet extraction)
    autoencoder_similarity[~has_spikes, :] = 0
    autoencoder_similarity[:, ~has_spikes] = 0

    # Zero out self-similarity
    np.fill_diagonal(autoencoder_similarity, 0)

    # Penalize pairs with different peak channels
    amplitudes = np.max(templates, 1) - np.min(templates, 1)
    for i in tqdm(range(n_units), desc="Calculating similarity metric"):
        for j in range(n_units):
            if i >= j:
                continue

            unit_i_peak_chan = peak_chans[unit_ids[i]]
            unit_j_peak_chan = peak_chans[unit_ids[j]]

            # Penalize by geometric mean of cross-decay
            if (
                (amplitudes[i, unit_j_peak_chan] == 0)
                or (amplitudes[i, unit_i_peak_chan] == 0)
                or (amplitudes[j, unit_i_peak_chan] == 0)
                or (amplitudes[j, unit_j_peak_chan] == 0)
            ):
                autoencoder_similarity[i, j] = 0
                continue
            else:
                decay_pen_raw = np.sqrt(
                    amplitudes[i, unit_j_peak_chan]
                    / amplitudes[i, unit_i_peak_chan]
                    * amplitudes[j, unit_i_peak_chan]
                    / amplitudes[j, unit_j_peak_chan]
                )

            autoencoder_similarity[i, j] *= decay_pen_raw
            autoencoder_similarity[j, i] = autoencoder_similarity[i, j]

    return autoencoder_similarity


def _create_dataloaders(spikes, cl_ids, batch_size):
    """Split spikes into stratified train/test sets and return class-balanced DataLoaders for each."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    labels = cl_ids

    # stratified splitting needs >= 2 spikes per unit: units with a single spike go to the train set only
    unit_labels, unit_counts = np.unique(labels, return_counts=True)
    is_single = np.isin(labels, unit_labels[unit_counts < 2])
    all_indices = np.arange(len(spikes))
    train_indices, test_indices = train_test_split(
        all_indices[~is_single],
        stratify=labels[~is_single],
        test_size=0.2,
        random_state=42,
    )
    train_indices = np.concatenate([train_indices, all_indices[is_single]])
    train_labels, train_counts = np.unique(labels[train_indices], return_counts=True)
    test_labels, test_counts = np.unique(labels[test_indices], return_counts=True)

    label_to_train_count = dict(zip(train_labels, train_counts))
    label_to_test_count = dict(zip(test_labels, test_counts))

    train_weights = [1 / label_to_train_count[label] for label in labels[train_indices]]
    test_weights = [1 / label_to_test_count[label] for label in labels[test_indices]]

    train_dataset = SpikeDataset(spikes[train_indices], labels[train_indices])
    test_dataset = SpikeDataset(spikes[test_indices], labels[test_indices])

    sampler = WeightedRandomSampler(
        weights=train_weights, num_samples=len(train_indices), replacement=True
    )
    test_sampler = WeightedRandomSampler(
        weights=test_weights, num_samples=len(test_indices), replacement=True
    )

    train_loader = DataLoader(train_dataset, batch_size=batch_size, sampler=sampler)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, sampler=test_sampler)
    return device, train_dataset, train_indices, test_indices, train_loader, test_loader


def compute_snippet_size(analyzer: SortingAnalyzer, autoencoder_params: dict):
    sampling_frequency = analyzer.sampling_frequency
    ms_before = autoencoder_params.get("ms_before", 1 / 3)
    ms_after = autoencoder_params.get("ms_after", 1.0)
    num_samples_before = round(ms_before * sampling_frequency / 1000)
    num_samples_after = round(ms_after * sampling_frequency / 1000)
    num_samples = num_samples_before + num_samples_after

    return (
        num_samples_before,
        num_samples_after,
        num_samples,
        autoencoder_params["num_channels"],
    )
