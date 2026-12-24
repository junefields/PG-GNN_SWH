# Physics-guided graph neural networks for significant wave height forecasting in complex coastal regions

This repository accompanies the manuscript *Physics-guided graph neural
networks for significant wave height forecasting in complex coastal
regions*. It provides the released spatial network components, the
field-model checkpoint and a representative hourly wind and wave sample.
The manuscript examines three forecasting strategies, illustrated below.

![Overview of the three forecasting strategies evaluated in the manuscript.](forecasting-strategies.png)

*Overview of the three forecasting strategies evaluated in the manuscript.*

The repository includes:

- the spatial network components described in the manuscript, in readable
  plain source;
- the trained field-model checkpoint used in the manuscript;
- a representative hourly wind and wave dataset (768 records) on the
  released triangle mesh.

## Files

| File | Role |
|---|---|
| `multiscale_diffusion_components.py` | Readable plain source of the spatial components: the 1/2/4-hop multi-scale diffusion front-end with learned softmax scale fusion, the wind-direction edge gate, and the eight-layer wind-gated processor with message and node MLPs |
| `checkpoints/field_model_weights.pth` | Trained weights of the field model used in the manuscript (inference only, no optimizer state), with recorded validation metrics |
| `sample_data/sample_data_2023-06.tar.gz` | 768 hourly records (2023-06-01 00:00 to 2023-07-02 23:00) on the 5,907-node triangle mesh (11,093 elements): SWH field (`hs`), ERA5 10 m wind components (`u10`, `v10`) interpolated onto the same mesh, and the mesh (`grid_from_grd.nc`) |
| `forecasting-strategies.png` | Overview of the three forecasting strategies evaluated in the manuscript |

## Model architecture

The complete network architecture and the three forecasting configurations
are described in the manuscript. The released Python module implements
only the following spatial components
(`multiscale_diffusion_components.py`):

1. **Multi-scale diffusion front-end** — parallel 1-, 2- and 4-hop
   incoming-neighbour sum diffusion without degree normalization, followed
   by scale-specific two-layer MLPs and per-node softmax fusion of the
   three scale representations. Ablated in Table S1 of the supplementary
   material.
2. **Wind-direction edge gate** — for each directed edge (sender to
   receiver), the raw U10/V10 vectors at its two endpoints are averaged
   before normalization; the gate is β_ij = σ(τ · s_ij), where s_ij is the
   cosine between that local wind direction and the edge direction, and
   τ = 5.0. In every message-passing layer the gate multiplies the raw edge
   interaction before message aggregation.
3. **Eight-layer wind-gated processor** — eight separately parameterized
   message-passing layers. In each layer the gated edge state is transformed
   by a message MLP before incoming sum aggregation, and the node state is
   updated by a node MLP; both node and edge latent states are passed to
   the next layer.

The module operates on already-encoded node and edge latents; it does not
include the input encoders, output decoder, temporal predictor,
preprocessing, training, or the recursive 72-h inference pipeline.
Parameter keys in `checkpoints/field_model_weights.pth` follow the original
training implementation and are not a drop-in `state_dict` for the
refactored classes in `multiscale_diffusion_components.py`.

## Sample data (768 hourly records)

`sample_data/sample_data_2023-06.tar.gz` contains:

```
sample_data_2023-06/
  ASW_2023_on_grid.nc      # hs(time, node): SWH in m, 768 x 5,907
  U10_2023_on_fvcom.nc     # u10(time, node): ERA5 10 m eastward wind in m s-1, 768 x 5,907
  V10_2023_on_fvcom.nc     # v10(time, node): ERA5 10 m northward wind in m s-1, 768 x 5,907
  grid_from_grd.nc         # lon(node), lat(node), nv(element, 3): triangle mesh, 1-based node indices
```

The SWH and wind datasets each contain 768 hourly records from
2023-06-01 00:00 through 2023-07-02 23:00 (hours since 2023-06-01 00:00)
on a **5,907-node mesh (11,093 triangular elements)**. With a 240 h
historical input window ending at the initialization time and hourly lead
times up to 72 h, valid initialization times lie between 2023-06-10 23:00
and 2023-06-29 23:00 (inclusive).

The provided data support constructing complete historical-input and
future-forcing windows for such initialization times. Reproducing a full
spatial forecast additionally requires the temporal network, spatial model
assembly, preprocessing and recursive inference implementation described in
the manuscript. These execution scripts are not included in this repository.

The complete model development and test datasets are not redistributed in
this repository. Refer to the manuscript for the data sources and partitions.

## Code availability and requests

This repository publicly releases the spatial components described above,
the field-model checkpoint, and one 768-record representative sample of
input data.

The complete forecasting pipeline (temporal predictor, input/output encoders,
Gaussian localization, training scripts and recursive 72-h inference) and
the full development/test datasets are not redistributed here. For academic,
non-commercial research they are available from the corresponding author
upon reasonable request:

> **Haiqing Yu** (corresponding author) — yuhaiqing@sdu.edu.cn

Please state your name, affiliation and intended use, and cite the
manuscript.

## Requirements

Python 3.9+, PyTorch 2.x. The module imports only `torch`.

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
forecasting in complex coastal regions*, Ocean Engineering, 380, 130222.
https://doi.org/10.1016/j.oceaneng.2026.130222
