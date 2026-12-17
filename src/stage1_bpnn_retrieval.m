function results = stage1_bpnn_retrieval(dataTbl, trainRatio, bpnnOpts)
%STAGE1_BPNN_RETRIEVAL Stage-1 BPNN land PWV retrieval from FY-3D MWRI.
%
%   results = stage1_bpnn_retrieval(dataTbl, trainRatio, bpnnOpts)
%
%   Implements Eq. (7):
%       PWV_ERA5 = f_BPNN(Lat, Lon, H, dTb_18, dTb_23, dTb_36, dTb_89)
%
%   Inputs:
%       dataTbl    - Table with columns:
%                    Lat, Lon, dTb_18, dTb_23, dTb_36, dTb_89, DEM, PWV_ERA5
%       trainRatio - Fraction of samples used for training (default: 0.80)
%       bpnnOpts   - Optional options struct passed to train_bpnn_model
%
%   Output:
%       results    - Struct containing trained model, validation predictions,
%                    ground-truth targets, and accuracy metrics.
%
%   License: MIT

    if nargin < 2 || isempty(trainRatio), trainRatio = 0.80;    end
    if nargin < 3 || isempty(bpnnOpts),   bpnnOpts   = struct(); end
    if ~isfield(bpnnOpts, 'seed'),        bpnnOpts.seed = 42;    end

    featureCols = {'Lat', 'Lon', 'DEM', 'dTb_18', 'dTb_23', 'dTb_36', 'dTb_89'};
    X = table2array(dataTbl(:, featureCols));
    y = double(dataTbl.PWV_ERA5);

    valid = all(isfinite(X), 2) & isfinite(y);
    X = X(valid, :);
    y = y(valid);

    nSamples = size(X, 1);
    rng(bpnnOpts.seed, 'twister');
    perm = randperm(nSamples);
    nTrain = floor(nSamples * trainRatio);

    trIdx = perm(1:nTrain);
    vaIdx = perm(nTrain+1:end);

    model = train_bpnn_model(X(trIdx, :), y(trIdx), bpnnOpts);

    yPredTrain = model.predict(X(trIdx, :));
    yPredVal   = model.predict(X(vaIdx, :));

    results.model        = model;
    results.trainMetrics = evaluate_metrics(yPredTrain, y(trIdx));
    results.valMetrics   = evaluate_metrics(yPredVal,   y(vaIdx));
    results.yValTrue     = y(vaIdx);
    results.yValPred     = yPredVal;
end
