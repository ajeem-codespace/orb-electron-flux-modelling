# Van Allen Belt Electron Flux Modelling

LSTM-based models for predicting medium-energy electron flux in the Van Allen radiation belts. Accompanying code and trained checkpoints for the manuscript submitted to *Space Weather*.

## Overview

Four energy channels are modelled (54 keV, 235 keV, 597 keV, and 909 keV) using Van Allen Probes (RBSP) observations. Each model is an LSTM encoder followed by a channel-specific MLP head.

## Requirements

Python ≥ 3.10 and PyTorch ≥ 2.0. Install dependencies with:

```bash
pip install -r requirements.txt
```

## Data

The dataset used in this work comprises preprocessed electron flux observations from the Van Allen Probes MagEIS instrument ([CDAWeb](https://cdaweb.gsfc.nasa.gov/pub/data/rbsp/)) and solar wind parameters and geomagnetic indices from the [OMNI dataset](https://omniweb.gsfc.nasa.gov/) for LSTM The preprocessed dataset is generated using `scripts/preprocess.py`.

## Trained Checkpoints

The selected pre-trained weights are included under `checkpoints/`:

| Energy | Epoch | Path |
|:------:|:-----:|:-----|
| 54 keV | 9 | `checkpoints/54kev/29-09-2026_11-24-56/54kev_9.pth` |
| 235 keV | 9 | `checkpoints/235kev/29-09-2026_11-26-12/235kev_9.pth` |
| 597 keV | 17 | `checkpoints/597kev/29-09-2026_12-25-50/597kev_17.pth` |
| 909 keV | 11 | `checkpoints/909kev/29-09-2026_12-26-39/909kev_11.pth` |

## License

MIT — see [LICENSE](LICENSE).