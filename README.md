# FY3D-MWRI-PWV-Cascade

MATLAB implementation of the **two-stage cascaded machine learning framework** for all-weather land Precipitable Water Vapor (PWV) retrieval and GNSS precision calibration using FY-3D Microwave Radiation Imager (MWRI) brightness temperature observations.

## Method Overview

1. **Stage 1 — Spatially Complete Land PWV Retrieval (`src/stage1_match_mwri_era5.m`, `src/stage1_bpnn_retrieval.m`)**
   - Extracts Level-1 FY-3D MWRI brightness temperatures (`scale = 0.01`, `offset = 327.68 K`) and computes vertical–horizontal polarization differences ($\Delta Tb = Tb_V - Tb_H$) at **18.7, 23.8, 36.5, and 89 GHz**.
   - Performs spatiotemporal nearest-neighbor matching against ERA5 hourly total column water vapor (`tcwv`).
   - Trains a single-hidden-layer Back-Propagation Neural Network (BPNN; `tansig`/`purelin`, Levenberg–Marquardt `trainlm`, `mapminmax` normalization to `[0, 1]` and `[-1, 1]`, hidden neuron grid search $\lfloor\sqrt{m+n}\rfloor + a,\ a \in \{1,\dots,10\}$) mapping `[Lat, Lon, DEM, dTb_18, dTb_23, dTb_36, dTb_89]` to land PWV.

2. **Stage 2 — GNSS Precision Calibration (`src/spatial_farthest_split.m`, `src/stage2_gnss_calibration.m`)**
   - Partitions stations by climate zone and elevation thresholds (`> 2600 m`, `600–2600 m`, `< 600 m`).
   - Splits unique GNSS stations within each subregion into **80% training** and **20% independent spatial validation** stations via an iterative greedy farthest-point strategy (`spatial_farthest_split.m`).
   - Trains and evaluates a univariate **linear regression baseline** (`PWV_GNSS = a * PWV_MWRI + b`) and a **BPNN precision calibration model** (`[Lat, Lon, H, DOY, PWV_MWRI] -> PWV_GNSS`).
   - Computes unified accuracy metrics (`src/evaluate_metrics.m`): `RMSE`, `BIAS` (`pred - ref`), `MAE`, and Pearson correlation `R`.

## Repository Structure

```text
FY3D-MWRI-PWV-Cascade/
├── LICENSE                         # MIT License
├── README.md                       # Documentation and usage guide
├── .gitignore
├── src/
│   ├── stage1_match_mwri_era5.m    # FY-3D MWRI HDF5 & ERA5 NetCDF preprocessing/matching
│   ├── stage1_bpnn_retrieval.m     # Stage-1 BPNN land PWV retrieval
│   ├── stage2_gnss_calibration.m   # Stage-2 regional Linear & BPNN GNSS calibration
│   ├── spatial_farthest_split.m    # Greedy farthest-point 80%/20% station partitioning
│   ├── train_bpnn_model.m          # Shared BPNN training & hidden-node grid search
│   └── evaluate_metrics.m          # Unified RMSE, BIAS (pred - ref), MAE, and R metrics
└── demo/
    ├── run_demo.m                  # One-click end-to-end verification script
    ├── generate_demo_data.m        # Reproducible synthetic demo dataset generator
    ├── demo_stage1.csv             # Lightweight synthetic Stage-1 test samples (600 rows)
    └── demo_stage2.csv             # Lightweight synthetic Stage-2 test samples (2,700 rows)
```

## Requirements

- **Software**: MATLAB R2020a or later
- **Toolboxes**: Deep Learning Toolbox (formerly Neural Network Toolbox), Statistics and Machine Learning Toolbox
- **Hardware**: Standard personal computer (CPU with ≥ 8 GB RAM; no GPU required)

## Quick Start (End-to-End Demo)

1. Clone or download this repository and open MATLAB in the repository root directory.
2. Run the end-to-end verification script:
   ```matlab
   run('demo/run_demo.m')
   ```
3. The script loads the lightweight synthetic demonstration datasets (`demo/demo_stage1.csv` and `demo/demo_stage2.csv`), executes Stage-1 BPNN retrieval and Stage-2 regional Linear vs. BPNN calibration with 80%/20% greedy farthest-point station splitting, and prints validation RMSE and BIAS summaries in the Command Window.

## Using Real Operational Datasets

To run the pipeline on operational observations:

1. **FY-3D MWRI Level-1 HDF5**: Download from the National Satellite Meteorological Center (NSMC, https://satellite.nsmc.org.cn/).
2. **ERA5 Hourly Reanalysis (`tcwv`)**: Download from the Copernicus Climate Change Service (C3S) Climate Data Store (https://cds.climate.copernicus.eu/).
3. **CMONOC GNSS ZTD / PWV**: Obtainable from the Crustal Movement Observation Network of China (CMONOC) subject to institutional data-access policies.
4. Run Stage-1 matching and retrieval:
   ```matlab
   addpath('src');
   matched = stage1_match_mwri_era5('/path/to/mwri_hdf_dir', '/path/to/era5_tcwv.nc');
   stage1Res = stage1_bpnn_retrieval(matched, 0.80);
   ```
5. Prepare a matched MWRI–GNSS table with columns `Region, Lat, Lon, H, DOY, PWV_MWRI, PWV_GNSS` and run Stage-2 calibration:
   ```matlab
   stage2Res = stage2_gnss_calibration(gnssMatchedTable, 0.80);
   disp(stage2Res.regionTable);
   ```

> **Note on Demonstration Data**: Because raw CMONOC GNSS station observations cannot be publicly redistributed under institutional data-access policies and full annual FY-3D/ERA5 archives span tens of gigabytes, this repository includes lightweight synthetic demonstration CSV datasets (`demo/demo_stage1.csv`, `demo/demo_stage2.csv`) strictly for verifying code functionality and reproducibility.

## License

This project is released under the **MIT License**. See [LICENSE](LICENSE) for details.
