function summary = stage2_gnss_calibration(dataTbl, trainRatio, bpnnOpts)
%STAGE2_GNSS_CALIBRATION Stage-2 GNSS precision calibration (Linear & BPNN).
%
%   summary = stage2_gnss_calibration(dataTbl, trainRatio, bpnnOpts)
%
%   Implements Section 3 Stage-2 calibration across climate-elevation zones:
%     - Elevation partitioning thresholds:
%         Zone I   : H > 2600 m
%         Zone II  : 600 m <= H <= 2600 m
%         Zone III : H < 600 m
%     - Spatial station partitioning via greedy farthest-point selection
%       (default: 80% training stations, 20% independent validation stations)
%     - Baseline linear calibration model (Eq. 8):
%         PWV_GNSS = a * PWV_MWRI + b
%     - BPNN precision calibration model (Eq. 9):
%         PWV_GNSS = f_BPNN(Lat, Lon, DOY, H, PWV_MWRI)
%     - Unified evaluation metrics (Eqs. 10-11, BIAS = pred - GNSS)
%
%   Inputs:
%       dataTbl    - Table with columns:
%                    Region, Lat, Lon, H, DOY, PWV_MWRI, PWV_GNSS
%                    (If 'Region' is omitted, zones are assigned from H.)
%       trainRatio - Training station ratio (default: 0.80)
%       bpnnOpts   - Optional options struct passed to train_bpnn_model
%
%   Output:
%       summary    - Struct with fields:
%                    .regionTable    - Summary table of RMSE & BIAS per region
%                    .overall        - Overall metrics across all validation samples
%                    .regionDetails  - Per-region models and station predictions
%
%   License: MIT

    if nargin < 2 || isempty(trainRatio), trainRatio = 0.80;     end
    if nargin < 3 || isempty(bpnnOpts),   bpnnOpts   = struct(); end
    if ~isfield(bpnnOpts, 'seed'),        bpnnOpts.seed = 42;    end

    % Remove invalid or zero records consistent with preprocessing
    valid = isfinite(dataTbl.Lat) & isfinite(dataTbl.Lon) & ...
            isfinite(dataTbl.H)   & isfinite(dataTbl.DOY) & ...
            isfinite(dataTbl.PWV_MWRI) & isfinite(dataTbl.PWV_GNSS) & ...
            dataTbl.Lat ~= 0 & dataTbl.DOY ~= 0 & ...
            dataTbl.PWV_MWRI ~= 0 & dataTbl.PWV_GNSS ~= 0;
    dataTbl = dataTbl(valid, :);

    % Assign elevation zone labels if Region column is not provided
    if ~ismember('Region', dataTbl.Properties.VariableNames)
        zoneLabel = repmat("Zone-II", height(dataTbl), 1);
        zoneLabel(dataTbl.H > 2600) = "Zone-I";
        zoneLabel(dataTbl.H < 600)  = "Zone-III";
        dataTbl.Region = zoneLabel;
    else
        dataTbl.Region = string(dataTbl.Region);
    end

    regions = unique(dataTbl.Region, 'stable');
    nReg    = numel(regions);

    regNames    = strings(nReg, 1);
    nValStns    = zeros(nReg, 1);
    origRMSE    = zeros(nReg, 1); origBIAS = zeros(nReg, 1);
    linRMSE     = zeros(nReg, 1); linBIAS  = zeros(nReg, 1);
    bpnnRMSE    = zeros(nReg, 1); bpnnBIAS = zeros(nReg, 1);

    allValGNSS  = [];
    allValOrig  = [];
    allValLin   = [];
    allValBPNN  = [];

    regionDetails = struct();

    for r = 1:nReg
        regName = regions(r);
        sub = dataTbl(dataTbl.Region == regName, :);

        % Identify unique GNSS stations by (Lat, Lon)
        [uniqCoords, ~, stnId] = unique([sub.Lat, sub.Lon], 'rows', 'stable');
        if size(uniqCoords, 1) < 2
            warning('Region %s has fewer than 2 stations; skipping.', regName);
            continue;
        end

        [trStnIdx, vaStnIdx] = spatial_farthest_split(uniqCoords, trainRatio);
        isTrainRow = ismember(stnId, trStnIdx);
        isValRow   = ismember(stnId, vaStnIdx);

        trTbl = sub(isTrainRow, :);
        vaTbl = sub(isValRow,   :);

        % Features: [Lat, Lon, H, DOY, PWV_MWRI]
        X_tr = [trTbl.Lat, trTbl.Lon, trTbl.H, trTbl.DOY, trTbl.PWV_MWRI];
        y_tr = trTbl.PWV_GNSS;

        X_va = [vaTbl.Lat, vaTbl.Lon, vaTbl.H, vaTbl.DOY, vaTbl.PWV_MWRI];
        y_va = vaTbl.PWV_GNSS;

        % 1. Linear regression baseline (Eq. 8)
        linCoeff  = polyfit(trTbl.PWV_MWRI, y_tr, 1);
        y_va_lin  = polyval(linCoeff, vaTbl.PWV_MWRI);

        % 2. BPNN precision calibration model (Eq. 9)
        if ~isfield(bpnnOpts, 'verbose') || bpnnOpts.verbose
            fprintf('\n--- Region: %s (Train stations: %d, Val stations: %d) ---\n', ...
                    regName, numel(trStnIdx), numel(vaStnIdx));
        end
        bpnnModel = train_bpnn_model(X_tr, y_tr, bpnnOpts);
        y_va_bpnn = bpnnModel.predict(X_va);

        % 3. Unified accuracy evaluation (Eqs. 10-11, BIAS = pred - GNSS)
        mOrig = evaluate_metrics(vaTbl.PWV_MWRI, y_va);
        mLin  = evaluate_metrics(y_va_lin,       y_va);
        mBPNN = evaluate_metrics(y_va_bpnn,      y_va);

        regNames(r) = regName;
        nValStns(r) = numel(vaStnIdx);
        origRMSE(r) = mOrig.RMSE; origBIAS(r) = mOrig.BIAS;
        linRMSE(r)  = mLin.RMSE;  linBIAS(r)  = mLin.BIAS;
        bpnnRMSE(r) = mBPNN.RMSE; bpnnBIAS(r) = mBPNN.BIAS;

        allValGNSS = [allValGNSS; y_va(:)];           %#ok<AGROW>
        allValOrig = [allValOrig; vaTbl.PWV_MWRI(:)]; %#ok<AGROW>
        allValLin  = [allValLin;  y_va_lin(:)];       %#ok<AGROW>
        allValBPNN = [allValBPNN; y_va_bpnn(:)];      %#ok<AGROW>

        fieldKey = matlab.lang.makeValidName(char(regName));
        regionDetails.(fieldKey) = struct( ...
            'trainStations', uniqCoords(trStnIdx, :), ...
            'valStations',   uniqCoords(vaStnIdx, :), ...
            'linearCoeff',   linCoeff, ...
            'bpnnModel',     bpnnModel, ...
            'metricsOrig',   mOrig, ...
            'metricsLinear', mLin, ...
            'metricsBPNN',   mBPNN);
    end

    summary.regionTable = table( ...
        regNames, nValStns, origRMSE, origBIAS, linRMSE, linBIAS, bpnnRMSE, bpnnBIAS, ...
        'VariableNames', {'Region', 'ValStations', ...
                          'Orig_RMSE', 'Orig_BIAS', ...
                          'Linear_RMSE', 'Linear_BIAS', ...
                          'BPNN_RMSE', 'BPNN_BIAS'});

    summary.overall.original = evaluate_metrics(allValOrig, allValGNSS);
    summary.overall.linear   = evaluate_metrics(allValLin,  allValGNSS);
    summary.overall.bpnn     = evaluate_metrics(allValBPNN, allValGNSS);
    summary.regionDetails    = regionDetails;
end
