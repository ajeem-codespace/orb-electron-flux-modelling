# Van Allen Belt Electron Flux Modelling

LSTM-based models for predicting medium energy electron flux in the Van Allen radiation belts. Accompanying code and trained checkpoints for the manuscript submitted to *Space Weather*.

## Overview

Three energy channels are modelled (54 keV, 235 keV, 597 keV) using Van Allen Probes (RBSP) observations. Each model is an LSTM encoder followed by a channel-specific MLP head.


## Requirements

Python ≥ 3.10, PyTorch ≥ 2.0. Install dependencies with:

```bash
pip install -r requirements.txt
```

## Data

The dataset used in this work is based on the curated dataset by [Ma et al. (2022)](https://doi.org/10.5281/zenodo.6299967), which comprises electron flux observations from the Van Allen Probes MagEIS instrument ([CDAWeb](https://cdaweb.gsfc.nasa.gov/pub/data/rbsp/)) and solar wind parameters and geomagnetic indices from the [OMNI dataset](https://omniweb.gsfc.nasa.gov/). The preprocessed dataset used for training can be reproduced via `scripts/download.py` and `scripts/preprocess.py`.

## Trained Checkpoints

Pre-trained weights (epoch 10) are included under `checkpoints/`:

| Energy  | Path |
|:-------:|:-----|
| 54 keV  | `checkpoints/54kev/05-01-2026_01-34-02/54kev_10.pth` |
| 235 keV | `checkpoints/235kev/07-01-2026_16-03-32/235kev_10.pth` |
| 597 keV | `checkpoints/597kev/11-01-2026_10-47-29/597kev_10.pth` |

## License

MIT — see [LICENSE](LICENSE).
