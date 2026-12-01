# Physics-guided graph neural networks for significant wave height forecasting in complex coastal regions

Components and resources released in support of the manuscript, covering
the forecasting pipeline referred to as **Strategy III** (two-stage
forecast-conditioned reconstruction, hourly resolution, 72-h forecast).

![The three forecasting strategies](forecasting-strategies.png)

*The three forecasting strategies compared in the manuscript; Strategy III
(the pipeline these resources support) conditions the field reconstruction
model on the single-point forecast.*

The model architectures follow published formulations (see References) and
are fully described in the manuscript; they are therefore **not restated in
code here**. This repository releases instead:

1. the components introduced **beyond** the reference formulations, in
   readable plain source;
2. the trained **weights of the field model** used by Strategy III;
3. a **one-month sample dataset** (June 2023) of the model driving data.

## Files

| File | Role |
|---|---|
| `multiscale_diffusion_components.py` | Readable plain source of the two components introduced beyond the reference graph-network formulation: the multi-scale (1/2/4-hop) diffusion front-end with learned scale fusion, and the wind-direction edge gate |
| `checkpoints/field_model_weights.pth` | Trained weights of the field model used by Strategy III (per-lead SWH reconstruction on the triangle grid), plus per-lead validation metrics |
| `sample_data/sample_data_2023-06.tar.gz` | One-month sample of the driving data: hourly SWH field on the complete 5,907-node triangle mesh (11,093 elements) of the locally refined subregion and the ERA5 10 m wind components (U10/V10) interpolated onto the same mesh, 2023-06-01 00:00 to 2023-07-02 23:00, plus the mesh (NetCDF) |

## Model architecture

The base models are those described in the manuscript and follow the
published literature listed under References. This repository documents
only the components we introduce on top of them
(`multiscale_diffusion_components.py`):

1. **Multi-scale diffusion front-end** — parallel 1-, 2- and 4-hop
   neighbourhood diffusion with learned per-node softmax fusion of the
   three scale embeddings (the reference formulation propagates one hop
   per processor step). Ablated in Table S1 of the supplementary material.
2. **Wind-direction edge gate** — edge messages in every propagation
   layer are scaled by `sigmoid(tau * cos(wind, edge))` (tau = 5.0),
   biasing message flow along the storm-forcing direction.

Parameter names and shapes in the released field-model weights correspond
one-to-one to these modules (e.g. `c1/c2/c4.0.weight (128, 256)`,
`attn.0.weight (128, 384)`, `attn.2.weight (3, 128)`,
`e_nets.k.0.weight (128, 384)`, `n_nets.k.0.weight (128, 256)`,
k = 0..7).

## Field-model weights

```
checkpoints/field_model_weights.pth
SHA256 eb82a3773b2d6b51edfe3d10ed14cf9e52a59aab8a56220b0a4a6c889643df79
```

Inference-only weights (no optimizer state); training-time paths and
configuration strings have been removed.

## Sample data (one month)

```
sample_data/sample_data_2023-06.tar.gz
SHA256 917d54525d5485eec55b9c4a9e12fd8e3eeb83f90c68cc0acf8f475822c9a2c0
```

Contents (hourly resolution, triangle-grid NetCDF):

```
sample_data_2023-06/
  ASW_2023_on_grid.nc      # SWH (hs) on the triangle grid, 2023-06-01 00:00 - 2023-07-02 23:00
  U10_2023_on_fvcom.nc     # ERA5 10 m eastward wind on the same grid
  V10_2023_on_fvcom.nc     # ERA5 10 m northward wind on the same grid
  grid_from_grd.nc         # complete triangle mesh of the subregion (coordinates, nv connectivity)
```

All three forcing files carry an hourly `time` axis of 768 steps
(2023-06-01 00:00 to 2023-07-02 23:00) on the same **5,907-node triangle mesh
(11,093 elements)**, i.e. the complete locally refined subregion of the
computational domain. The model operates on the **5,845 active nodes** of that
mesh (the outer boundary ring of 62 nodes is excluded in training and
evaluation). The window is 30 verification days plus a
72-h wind tail:
every initialization time in June 2023 (00:00 to 24:00 on each day) has the
full 72 h of future U10/V10 forcing required by Strategy III, so a complete
1–72-h forecast is possible for all 30 June initializations, and the
verification month used for the case study in the manuscript can be
reproduced end to end. The full 2021-2024 forcing and
reconstruction data are subject to the upstream licences (FVCOM-SWAVE
hindcast; ERA5 re-analysis, Copernicus CDS) and are described in the Data
section of the manuscript; additional processed data for validation are
available from the corresponding author.

## Getting the forcing data directly from ERA5

The wind forcing in this repository is ERA5 hourly re-analysis (Copernicus
Climate Data Store, single-level product `reanalysis-era5-single-levels`,
variables `10m_u_component_of_wind` / `10m_v_component_of_wind`, hourly,
regular 0.25° grid). It can be downloaded directly instead of relying on
the sample:

1. Register at <https://cds.climate.copernicus.eu> and store your API key
   (see *Your personal settings → API keys*), then
   `pip install cdsapi`.
2. Download the U10/V10 fields over the study area
   (the mesh spans 119.63–119.97°E, 35.44–35.70°N; the example below uses a
   0.1° buffer):

```python
import cdsapi

c = cdsapi.Client()
c.retrieve(
    "reanalysis-era5-single-levels",
    {
        "product_type": "reanalysis",
        "variable": ["10m_u_component_of_wind", "10m_v_component_of_wind"],
        "year": "2023",
        "month": ["05", "06", "07"],
        "day": ["01", "02", "03", "04", "05", "06", "07", "08", "09", "10",
                "11", "12", "13", "14", "15", "16", "17", "18", "19", "20",
                "21", "22", "23", "24", "25", "26", "27", "28", "29", "30",
                "31"],
        "time": [f"{h:02d}:00" for h in range(24)],
        "area": [35.80, 119.55, 35.35, 120.05],  # north, west, south, east
        "format": "netcdf",
    },
    "era5_u10v10_2023.nc",
)
```

3. Interpolate the resulting U10/V10 onto the triangle mesh using the node
   coordinates in `grid_from_grd.nc` (bilinear / nearest interpolation on the
   0.25° grid; e.g. `scipy.interpolate.RegularGridInterpolator`) to obtain
   the per-node forcing used by the model.

The June 2023 processed files in `sample_data/` are provided so this step can
be skipped when reproducing the sample month.

## Requirements (for reading the components module)

Python 3.8+, PyTorch 2.x (the module's `__main__` runs a shape
self-check on a synthetic triangle graph; no data required).

## References

The model architectures are described in the manuscript and follow the
published literature below.

1. Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L.,
   Gomez, A. N., Kaiser, L., & Polosukhin, I. (2017). Attention is all
   you need. *Advances in Neural Information Processing Systems 30
   (NeurIPS 2017)*, 5998–6008.
   https://doi.org/10.48550/arXiv.1706.03762
2. Pfaff, T., Fortunato, M., Sanchez-Gonzalez, A., & Battaglia, P. W.
   (2021). Learning mesh-based simulation with graph networks.
   *International Conference on Learning Representations (ICLR)*.
   https://openreview.net/forum?id=roNqYL0_XP

If you use these resources, please also cite the manuscript they accompany:
*Physics-guided graph neural networks for significant wave height
forecasting in complex coastal regions*, Ocean Engineering.
