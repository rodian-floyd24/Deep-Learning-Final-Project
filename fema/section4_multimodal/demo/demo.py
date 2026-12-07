"""Small supervised weather encoders for a selected Florida NFIP teaching sample."""
from pathlib import Path
import hashlib
import json
import math

import numpy as np
import pandas as pd
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent
SEED = 42
EPOCHS = 12
LR = 0.01
WEIGHT_DECAY = 0.01
BRANCHES = ("radar", "text", "radar_text")


def load_inputs(root=ROOT):
    with np.load(root / "pilot.npz", allow_pickle=False) as archive:
        data = {key: archive[key] for key in archive.files}
    ids = data["id"]
    ix = data["context_index"].astype(np.int64)
    contexts = np.asarray(data["context_ids"]).astype(str)
    dates = np.asarray(data["context_dates"]).astype(str)
    tokens = data["tokens"]
    mask = data["attention_mask"]
    radar = data["radar"]
    assert len(ids) == len(np.unique(ids)) and len(contexts) == len(set(contexts))
    assert np.all((ix >= 0) & (ix < len(contexts))) and np.array_equal(contexts[ix], data["context_id"].astype(str))
    assert radar.shape == (len(contexts), 2, 128, 128) and np.isfinite(radar).all()
    assert np.isin(radar[:, 1], [0, 1]).all()
    assert np.allclose(radar[:, 0][radar[:, 1] == 0], 0) and radar[:, 0].min() >= 0 and radar[:, 0].max() <= 1
    assert tokens.shape == mask.shape == (len(contexts), 256)
    assert np.issubdtype(tokens.dtype, np.integer) and tokens.min() >= 0
    assert np.array_equal(mask, tokens != 0) and mask.any(axis=1).all()
    assert data["X"].shape == (len(ids), 115)
    for k in ("baseline", "gamma", "y"):
        assert data[k].shape == ids.shape and np.isfinite(data[k]).all() and np.min(data[k]) > 0
    train = data["split"].astype(str) == "train"
    val = data["split"].astype(str) == "validation"
    assert (train | val).all() and train.any() and val.any()
    t_contexts = np.unique(ix[train])
    v_contexts = np.unique(ix[val])
    assert not np.intersect1d(t_contexts, v_contexts).size
    assert max(dates[t_contexts]) < min(dates[v_contexts])
    # Tokenization uses a vocabulary learned on full, unique training documents.
    # An ID learned beyond position 256 can first appear in a truncated validation sequence.
    return data


class WeatherCorrection(nn.Module):
    def __init__(self, branch, vocabulary_size):
        super().__init__()
        self.branch = branch
        width = 0
        if branch in ("radar", "radar_text"):
            self.image = nn.Sequential(
                nn.AvgPool2d(2), nn.Conv2d(2, 8, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                nn.Conv2d(8, 8, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten()
            )
            width += 8
        if branch in ("text", "radar_text"):
            self.embedding = nn.Embedding(vocabulary_size, 8, padding_idx=0)
            nn.init.zeros_(self.embedding.weight[1])  # Neutral starting embedding for unknown words.
            self.token_score = nn.Linear(8, 1, bias=False)
            width += 8
        self.head = nn.Linear(width, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, tiles, tokens, mask):
        features = []
        if self.branch in ("radar", "radar_text"):
            features.append(self.image(tiles))
        if self.branch in ("text", "radar_text"):
            embeddings = self.embedding(tokens)
            scores = self.token_score(embeddings).squeeze(-1)
            weights = torch.softmax(scores.masked_fill(~mask, -torch.inf), dim=1)
            features.append(torch.sum(embeddings * weights.unsqueeze(-1), dim=1))
        return torch.exp(math.log(2) * torch.tanh(self.head(torch.cat(features, dim=1)).squeeze(1)))


def _training_tokens(data):
    # Only IDs actually observed in training sequences can learn embeddings.
    # Remap tokens previously learned from long document tails to UNK if necessary.
    train = data["split"].astype(str) == "train"
    ix = np.unique(data["context_index"][train])
    seen = np.unique(data["tokens"][ix])
    n = int(max(1, seen.max())) + 1
    if n > 100_000:
        raise ValueError("Unexpected vocabulary size")
    return n, seen


def replay_encoders(features, checkpoint_path, vocabulary_path=ROOT / "vocabulary.json"):
    """Replay the encoders from intake-only arrays carrying the original token IDs."""
    saved = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    assert hashlib.sha256(vocabulary_path.read_bytes()).hexdigest() == saved["vocabulary_sha256"]
    tokens = np.asarray(features["tokens"])
    supported = saved["seen_token_ids"].numpy()
    t = torch.as_tensor(np.where(np.isin(tokens, supported), tokens, 1), dtype=torch.long)
    m = torch.as_tensor(features["attention_mask"], dtype=torch.bool)
    x = torch.as_tensor(features["radar"], dtype=torch.float32)
    ix = np.asarray(features["context_index"], dtype=np.int64)
    b = np.asarray(features["baseline"], dtype=np.float64)
    assert np.array_equal(tokens != 0, m.numpy()) and m.any(dim=1).all()
    assert torch.isfinite(x).all() and np.isfinite(b).all() and (b > 0).all()
    predictions = {}
    for branch in BRANCHES:
        model = WeatherCorrection(branch, saved["vocabulary_size"])
        model.load_state_dict(saved["states"][branch])
        model.eval()
        with torch.no_grad():
            factors = model(x, t, m).numpy().astype(float)
        predictions[branch] = b * factors[ix]
    return predictions


def fit_demo(data, out=OUT):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    ids = data["id"]
    partition = data["split"].astype(str)
    tr = partition == "train"
    va = partition == "validation"
    ix = np.asarray(data["context_index"], dtype=np.int64)
    ci, claim_to_train_context = np.unique(ix[tr], return_inverse=True)
    ixtr = torch.as_tensor(claim_to_train_context, dtype=torch.long)
    dates = np.asarray(data["context_dates"]).astype(str)[ix]
    _, day_row, day_n = np.unique(dates[tr], return_inverse=True, return_counts=True)
    weight = 1.0 / day_n[day_row]
    weight /= weight.sum()
    n_tokens, seen = _training_tokens(data)
    token_np = np.where(np.isin(data["tokens"], seen), data["tokens"], 1)
    x = torch.as_tensor(data["radar"], dtype=torch.float32)
    t = torch.as_tensor(token_np, dtype=torch.long)
    m = torch.as_tensor(data["attention_mask"], dtype=torch.bool)
    train_x, train_t, train_m = x[ci], t[ci], m[ci]
    b = np.asarray(data["baseline"], dtype=np.float64)
    y = np.asarray(data["y"], dtype=np.float64)
    scale = float(y[tr].mean())
    train_b = torch.tensor(b[tr] / scale, dtype=torch.float64)
    train_y = torch.tensor(y[tr] / scale, dtype=torch.float64)
    train_w = torch.tensor(weight, dtype=torch.float64)
    # Least-squares calibration under the same date weights and multiplicative bounds.
    scalar = float(np.clip(np.dot(weight * b[tr], y[tr]) / np.dot(weight * b[tr], b[tr]), 0.5, 2.0))
    predictions = {"gamma": np.asarray(data["gamma"], dtype=float), "hybrid": b, "hybrid_scalar": scalar * b}
    history = []
    parameter_counts = {}
    states = {}
    for branch in BRANCHES:
        torch.manual_seed(SEED)
        network = WeatherCorrection(branch, n_tokens)
        parameter_counts[branch] = sum(p.numel() for p in network.parameters())
        optimizer = torch.optim.AdamW(network.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
        network.train()
        for step in range(1, EPOCHS + 1):
            optimizer.zero_grad(set_to_none=True)
            factor = network(train_x, train_t, train_m)[ixtr].double()
            if step == 1:
                assert torch.all(factor == 1), "Weather branches must start at the frozen hybrid"
            loss = (train_w * (train_b * factor - train_y).square()).sum()
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite training loss")
            history.append({"model": branch, "update": step, "train_date_balanced_rmse_before_update": math.sqrt(loss.item()) * scale})
            loss.backward()
            optimizer.step()
        network.eval()
        with torch.no_grad():
            factors = network(x, t, m).numpy().astype(float)
        assert np.all((factors >= 0.5 - 1e-7) & (factors <= 2 + 1e-7))
        predictions[branch] = b * factors[ix]
        states[branch] = {k: v.detach().cpu().clone() for k, v in network.state_dict().items()}
    out.mkdir(parents=True, exist_ok=True)
    checkpoint = out / "encoders.pt"
    temp = checkpoint.with_suffix(".partial")
    torch.save({"format_version": 1, "states": states, "vocabulary_size": n_tokens,
                "vocabulary_sha256": hashlib.sha256((ROOT / "vocabulary.json").read_bytes()).hexdigest(),
                "seen_token_ids": torch.from_numpy(seen.astype(np.int64)), "fitted_scalar": scalar}, temp)
    temp.replace(checkpoint)
    feature_keys = ("tokens", "attention_mask", "radar", "context_index", "baseline")
    replays = replay_encoders({k: data[k] for k in feature_keys}, checkpoint)
    for branch in BRANCHES:
        np.testing.assert_array_equal(replays[branch][va], predictions[branch][va])
    metrics = []
    for split, use in (("train", tr), ("validation", va)):
        for name, p in predictions.items():
            residual = p[use] - y[use]
            metrics.append(dict(split=split, model=name, claims=int(use.sum()), contexts=int(np.unique(ix[use]).size),
                                weather_dates=int(np.unique(dates[use]).size), rmse=float(np.sqrt(np.mean(residual**2))),
                                mae=float(np.mean(np.abs(residual))), observed_total=float(y[use].sum()),
                                predicted_total=float(p[use].sum()), predicted_share=float(p[use].sum()/y[use].sum())))
    result = pd.DataFrame(metrics)
    pairs = pd.DataFrame({"id": ids[va], "context_id": data["context_id"][va], "weather_day": dates[va],
                          "observed_2025usd": y[va], **{name: p[va] for name, p in predictions.items()}})
    assert pairs.id.is_unique
    out.mkdir(parents=True, exist_ok=True)
    result.to_csv(out / "metrics.csv", index=False)
    pairs.to_csv(out / "validation_predictions.csv", index=False)
    pd.DataFrame(history).to_csv(out / "training_history.csv", index=False)
    config = dict(seed=SEED, epochs=EPOCHS, learning_rate=LR, weight_decay=WEIGHT_DECAY,
                  train_mean_target=scale, fitted_scalar=scalar, embedding_vocabulary_size=n_tokens,
                  seen_train_token_ids=int(len(seen)), parameter_counts=parameter_counts,
                  validation_used_for_selection=False, validation_checkpoint_replay="exact",
                  checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                  training_code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  pilot_sha256=hashlib.sha256((ROOT / 'pilot.npz').read_bytes()).hexdigest())
    (out / "training_receipt.json").write_text(json.dumps(config, indent=2) + "\n")
    return result, pairs, config


def example(data, root=ROOT):
    import matplotlib.pyplot as plt

    training = data["split"].astype(str) == "train"
    ix = np.unique(data["context_index"][training])
    chosen = ix[np.argmax(data["radar"][ix, 1].mean(axis=(1, 2)))]
    key = str(data["context_ids"][chosen])
    keys = pd.read_csv(root / "context_keys.csv").set_index("context_id")
    docs = pd.read_csv(root / "text/context_text.csv").set_index("context_id")
    row, doc = keys.loc[key], docs.loc[key]
    tile = data["radar"][chosen]
    echo = tile[1].astype(bool)
    fig, ax = plt.subplots(figsize=(5.8, 3.7), constrained_layout=True)
    ax.set_facecolor("#eeeeee")
    reflectivity = np.ma.masked_where(~echo, 127 * tile[0] - 32)
    im = ax.imshow(reflectivity, vmin=-10, vmax=65, cmap="viridis", interpolation="nearest")
    ax.set_title(f"{row.county_name} County · {row.weather_day}\n18:00 UTC mapped reflectivity")
    ax.set_xlabel("County-centered crop (archive pixels)")
    ax.set_xticks([]); ax.set_yticks([])
    fig.colorbar(im, ax=ax, label="Reflectivity (dBZ)", extend="both")
    doc_text = (root / doc.text_path).read_text().split()
    return fig, {"context": key, "issue": doc.issue_utc, "excerpt": " ".join(doc_text[:34]) + (" …" if len(doc_text)>34 else ""),
                 "source": doc.source_url, "echo_fraction": float(echo.mean())}


if __name__ == "__main__":
    fit_demo(load_inputs())
