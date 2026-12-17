%% RUN_DEMO End-to-end verification of the FY3D-MWRI-PWV-Cascade framework.
%
%   Demonstrates both stages of the proposed two-stage cascaded machine
%   learning framework on lightweight synthetic demonstration datasets:
%     - Stage 1: BPNN land PWV retrieval from 18.7-89 GHz polarization
%                differences and geographic/topographic predictors (Eq. 7).
%     - Stage 2: Regional elevation partitioning, greedy farthest-point
%                spatial station split (80%/20%), linear baseline (Eq. 8),
%                and BPNN precision calibration (Eq. 9).
%
%   Usage:
%       Open MATLAB, navigate to the repository root or demo/ folder,
%       and execute:
%           run('demo/run_demo.m')
%
%   License: MIT

clear; clc;

demoDir = fileparts(mfilename('fullpath'));
repoDir = fileparts(demoDir);
addpath(fullfile(repoDir, 'src'));

stage1File = fullfile(demoDir, 'demo_stage1.csv');
stage2File = fullfile(demoDir, 'demo_stage2.csv');

% Regenerate synthetic demo CSV files automatically if missing
if ~isfile(stage1File) || ~isfile(stage2File)
    generate_demo_data(demoDir);
end

fprintf('=============================================================\n');
fprintf('  FY3D-MWRI-PWV-Cascade: End-to-End Synthetic Demo\n');
fprintf('=============================================================\n\n');

%% Stage 1: BPNN Land PWV Retrieval
fprintf('[Stage 1] Loading synthetic MWRI-ERA5 matched dataset...\n');
tblStage1 = readtable(stage1File);

bpnnOpts = struct('epochs', 1000, 'lr', 0.01, 'goal', 1e-6, ...
                  'searchRange', 1:10, 'seed', 42, 'verbose', true);

resStage1 = stage1_bpnn_retrieval(tblStage1, 0.80, bpnnOpts);
fprintf('\n[Stage 1 Validation Summary]\n');
fprintf('  Samples = %d | RMSE = %.2f mm | BIAS = %+.2f mm | R = %.3f\n\n', ...
        resStage1.valMetrics.N, resStage1.valMetrics.RMSE, ...
        resStage1.valMetrics.BIAS, resStage1.valMetrics.R);

%% Stage 2: Regional GNSS Precision Calibration (Linear vs. BPNN)
fprintf('[Stage 2] Loading synthetic MWRI-GNSS multi-region dataset...\n');
tblStage2 = readtable(stage2File);

bpnnOptsStage2 = bpnnOpts;
bpnnOptsStage2.verbose = false;

resStage2 = stage2_gnss_calibration(tblStage2, 0.80, bpnnOptsStage2);

fprintf('\n[Stage 2 Regional Validation Summary (Independent 20%% Stations)]\n');
disp(resStage2.regionTable);

mOrig = resStage2.overall.original;
mLin  = resStage2.overall.linear;
mBPNN = resStage2.overall.bpnn;
imprPct = (mOrig.RMSE - mBPNN.RMSE) / mOrig.RMSE * 100;

fprintf('[Stage 2 Overall Validation Summary (N = %d observations)]\n', mOrig.N);
fprintf('  Original MWRI-PWV : RMSE = %.2f mm | BIAS = %+.2f mm\n', mOrig.RMSE, mOrig.BIAS);
fprintf('  Linear calibration: RMSE = %.2f mm | BIAS = %+.2f mm\n', mLin.RMSE,  mLin.BIAS);
fprintf('  BPNN calibration  : RMSE = %.2f mm | BIAS = %+.2f mm (%.1f%% RMSE reduction)\n', ...
        mBPNN.RMSE, mBPNN.BIAS, imprPct);
fprintf('=============================================================\n');
