function generate_demo_data(outDir)
%GENERATE_DEMO_DATA Create lightweight synthetic demo CSV datasets.
%
%   generate_demo_data(outDir)
%
%   Generates two synthetic datasets in CSV format for end-to-end functional
%   verification of the two-stage cascaded PWV retrieval and calibration
%   framework without redistributing restricted CMONOC GNSS observations:
%     1. demo_stage1.csv - Synthetic FY-3D MWRI polarization differences
%                          paired with ERA5-like target PWV (600 samples).
%     2. demo_stage2.csv - Synthetic multi-region station time series across
%                          three representative climate-elevation zones
%                          (75 synthetic stations, 2,700 samples total).
%
%   License: MIT

    if nargin < 1 || isempty(outDir)
        outDir = fileparts(mfilename('fullpath'));
    end
    if ~exist(outDir, 'dir')
        mkdir(outDir);
    end

    rng(42, 'twister');

    %% 1. Synthetic Stage-1 dataset (MWRI polarization diffs -> ERA5 PWV)
    n1   = 600;
    lat1 = 20 + 28 * rand(n1, 1);
    lon1 = 85 + 40 * rand(n1, 1);
    dem1 = max(20, 3800 * exp(-((lon1 - 92) / 14).^2) + 250 * rand(n1, 1));

    % Synthetic brightness temperature polarization differences (Tb_V - Tb_H, K)
    dTb18 = 6 + 18 * rand(n1, 1);
    dTb23 = 0.85 * dTb18 + 2.0 * randn(n1, 1) + 2.5;
    dTb36 = 0.72 * dTb18 + 1.8 * randn(n1, 1) + 1.5;
    dTb89 = 0.45 * dTb18 + 1.5 * randn(n1, 1) + 0.8;

    % Nonlinear physically inspired PWV response (mm)
    pwvEra5 = 42.0 - 0.65 * (lat1 - 20) - 0.0055 * dem1 ...
              - 0.42 * dTb23 + 0.28 * dTb18 + 0.15 * (dTb36 - dTb89) ...
              + 3.5 * sin(0.08 * dTb23) + 1.2 * randn(n1, 1);
    pwvEra5 = max(1.5, pwvEra5);

    tbl1 = table(round(lat1, 4), round(lon1, 4), ...
                 round(dTb18, 3), round(dTb23, 3), round(dTb36, 3), round(dTb89, 3), ...
                 round(dem1, 1), round(pwvEra5, 3), ...
                 'VariableNames', {'Lat', 'Lon', 'dTb_18', 'dTb_23', 'dTb_36', 'dTb_89', 'DEM', 'PWV_ERA5'});
    writetable(tbl1, fullfile(outDir, 'demo_stage1.csv'));

    %% 2. Synthetic Stage-2 dataset (MWRI-PWV + spatiotemporal inputs -> GNSS PWV)
    zoneSpecs = {
        'TCC-II',   [38, 45], [88, 108], [800, 1800],  14.0,  1.2;
        'TRMC-III', [22, 30], [108, 120], [50,  450],  34.0, -1.6;
        'AC-I',     [29, 36], [85, 100], [3100, 4400],  9.0, -0.5
    };

    nStnPerZone = 25;
    doyGrid     = round(linspace(5, 360, 36))';

    regCol = strings(0, 1);
    latCol = []; lonCol = []; hCol = []; doyCol = []; mwriCol = []; gnssCol = [];

    for z = 1:size(zoneSpecs, 1)
        zName   = string(zoneSpecs{z, 1});
        latLim  = zoneSpecs{z, 2};
        lonLim  = zoneSpecs{z, 3};
        hLim    = zoneSpecs{z, 4};
        basePwv = zoneSpecs{z, 5};
        sysBias = zoneSpecs{z, 6};

        stnLat = latLim(1) + diff(latLim) * rand(nStnPerZone, 1);
        stnLon = lonLim(1) + diff(lonLim) * rand(nStnPerZone, 1);
        stnH   = hLim(1)   + diff(hLim)   * rand(nStnPerZone, 1);

        for s = 1:nStnPerZone
            nObs = numel(doyGrid);
            phase    = 2 * pi * (doyGrid - 105) / 365;
            seasonal = 0.55 * basePwv * sin(phase);
            gnssPwv  = max(1.5, basePwv + seasonal ...
                           - 0.002 * (stnH(s) - mean(hLim)) ...
                           + 1.5 * randn(nObs, 1));

            % Nonlinear phase-shifted seasonal + spatial + topographic residual
            nonlinErr = sysBias ...
                        + 3.2 * cos(phase) ...
                        + 1.6 * sin(2 * phase) ...
                        + 0.0030 * (stnH(s) - mean(hLim)) ...
                        + 0.45 * (stnLat(s) - mean(latLim)) ...
                        + 1.0 * randn(nObs, 1);
            mwriPwv = max(1.0, 0.94 * gnssPwv + nonlinErr);

            regCol  = [regCol;  repmat(zName, nObs, 1)];       %#ok<AGROW>
            latCol  = [latCol;  repmat(stnLat(s), nObs, 1)];   %#ok<AGROW>
            lonCol  = [lonCol;  repmat(stnLon(s), nObs, 1)];   %#ok<AGROW>
            hCol    = [hCol;    repmat(stnH(s), nObs, 1)];     %#ok<AGROW>
            doyCol  = [doyCol;  doyGrid];                      %#ok<AGROW>
            mwriCol = [mwriCol; mwriPwv];                      %#ok<AGROW>
            gnssCol = [gnssCol; gnssPwv];                      %#ok<AGROW>
        end
    end

    tbl2 = table(regCol, round(latCol, 4), round(lonCol, 4), round(hCol, 1), ...
                 doyCol, round(mwriCol, 3), round(gnssCol, 3), ...
                 'VariableNames', {'Region', 'Lat', 'Lon', 'H', 'DOY', 'PWV_MWRI', 'PWV_GNSS'});
    writetable(tbl2, fullfile(outDir, 'demo_stage2.csv'));

    fprintf('Generated synthetic demo datasets in: %s\n', outDir);
end
