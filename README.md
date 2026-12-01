# PG-GNN_SWH  
Physics-guided graph neural networks for significant wave height forecasting in complex coastal regions

This repository accompanies the PG-GNN_SWH manuscript. It provides selected
spatial network components, supporting resources and representative input
data. The manuscript examines three forecasting strategies, illustrated
below.

![Overview of the three forecasting strategies evaluated in the manuscript.](forecasting-strategies.png)

*Overview of the three forecasting strategies evaluated in the manuscript.*

The released Python module implements the spatial components described in
Sections 3.2.1 and 3.2.2. It does not provide the complete temporal network,
Gaussian localization, input/output encoders, training scripts or end-to-end
forecasting workflow. The full methodology is described in the manuscript;
underlying network concepts are credited to the referenced literature.
The repository includes:

- the components introduced beyond the reference formulations, in
  readable plain source;
- a supplied spatial field-model checkpoint;
- a representative hourly wind and wave dataset covering June 2023 and
  early July.

## Files

| File | Role |
|---|---|
| `multiscale_diffusion_components.py` | Readable plain source of the two components introduced beyond the reference graph-network formulation: the multi-scale (1/2/4-hop) diffusion front-end with learned scale fusion, and the wind-direction edge gate |
| `checkpoints/field_model_weights.pth` | Supplied spatial field-model weights and associated metadata |
| `sample_data/sample_data_2023-06.tar.gz` | One-month sample of the driving data: hourly SWH field on the complete 5,907-node triangle mesh (11,093 elements) of the locally refined subregion and the ERA5 10 m wind components (U10/V10) interpolated onto the same mesh, 2023-06-01 00:00 to 2023-07-02 23:00, plus the mesh (NetCDF) |

## Model architecture

The complete network architecture and the three forecasting configurations
are described in the manuscript. The released Python module implements
only the following spatial components
(`multiscale_diffusion_components.py`):

1. **Multi-scale diffusion front-end** — parallel 1-, 2- and 4-hop
   neighbourhood diffusion with learned per-node softmax fusion of the
   three scale embeddings (the reference formulation propagates one hop
   per processor step). Ablated in Table S1 of the supplementary material.
2. **Wind-direction edge gate** — edge messages in every propagation
   layer are scaled by β_ij = σ(τ · s_ij), where s_ij is the cosine
   between the local wind direction and the edge direction and τ = 5.0,
   biasing message flow along the storm-forcing direction.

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

The SWH and wind datasets each contain 768 hourly records from
2023-06-01 00:00 through 2023-07-02 23:00 on a **5,907-node mesh
(11,093 triangular elements)**. With a 240 h historical input window and a
72 h prediction window, a valid initialization time lies between
2023-06-10 23:00 and 2023-06-29 23:00 (inclusive).

The provided data support constructing complete historical-input and
future-forcing windows for such initialization times. Reproducing a full
spatial forecast additionally requires the temporal network, spatial model
assembly, preprocessing and recursive inference implementation described in
the manuscript. These execution scripts are not included in this repository.

The complete model development and test datasets are not redistributed in
this repository. Refer to the manuscript for the data sources and partitions.

## Requirements (for reading the components module)

Python 3.9+, PyTorch 2.x (the module's `__main__` runs a shape
self-check on a synthetic triangle graph; no data required).

## References

The model architectures are described in the manuscript and follow the
published literature below.

- Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L.,
  Gomez, A. N., Kaiser, L., & Polosukhin, I. (2017). Attention is all
  you need. *Advances in Neural Information Processing Systems 30
  (NeurIPS 2017)*, 5998–6008.
  https://doi.org/10.48550/arXiv.1706.03762
- Pfaff, T., Fortunato, M., Sanchez-Gonzalez, A., & Battaglia, P. W.
  (2021). Learning mesh-based simulation with graph networks.
  *International Conference on Learning Representations (ICLR)*.
  https://openreview.net/forum?id=roNqYL0_XP

If you use these resources, please also cite the manuscript they accompany:
*Physics-guided graph neural networks for significant wave height
forecasting in complex coastal regions*, Ocean Engineering.
