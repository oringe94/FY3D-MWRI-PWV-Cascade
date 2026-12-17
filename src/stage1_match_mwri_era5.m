function matched = stage1_match_mwri_era5(mwriDir, era5File, cfg)
%STAGE1_MATCH_MWRI_ERA5 Preprocess FY-3D MWRI L1 HDF5 and match with ERA5.
%
%   matched = stage1_match_mwri_era5(mwriDir, era5File, cfg)
%
%   Performs Stage-1 preprocessing described in Sections 2.2, 2.3, and 3:
%     1. Reads FY-3D MWRI L1 HDF5 brightness temperature (BT) datasets
%        ('/Calibration/EARTH_OBSERVE_BT_10_to_89GHz') and applies the
%        official scale factor (0.01) and offset (327.68 K).
%     2. Computes vertical-minus-horizontal polarization differences
%        (Delta Tb = Tb_V - Tb_H) at 18.7, 23.8, 36.5, and 89 GHz.
%     3. Clips observations to the China study domain (3-54 N, 73-136 E).
%     4. Matches each ERA5 hourly grid node to the nearest MWRI footprint
%        within maxDistDeg (default: 0.5 deg) and nearest hourly epoch.
%
%   Inputs:
%       mwriDir  - Directory containing FY-3D MWRI Level-1 *.HDF files
%       era5File - Path to ERA5 hourly NetCDF file containing 'tcwv'
%       cfg      - Optional config struct:
%                    .latRange   (default: [3, 54])
%                    .lonRange   (default: [73, 136])
%                    .maxDistDeg (default: 0.5)
%
%   Output:
%       matched  - Table with columns:
%                  Lat, Lon, dTb_18, dTb_23, dTb_36, dTb_89, DEM, PWV_ERA5
%
%   License: MIT

    if nargin < 3 || isempty(cfg), cfg = struct(); end
    if ~isfield(cfg, 'latRange'),   cfg.latRange   = [3, 54];    end
    if ~isfield(cfg, 'lonRange'),   cfg.lonRange   = [73, 136];  end
    if ~isfield(cfg, 'maxDistDeg'), cfg.maxDistDeg = 0.5;        end

    hdfFiles = dir(fullfile(mwriDir, '*.HDF'));
    if isempty(hdfFiles)
        error('stage1_match_mwri_era5:NoHDF', ...
              'No FY-3D MWRI .HDF files found in: %s', mwriDir);
    end

    % Read ERA5 grid coordinates and timestamps (hours since 1900-01-01)
    eraLon  = double(ncread(era5File, 'longitude'));
    eraLat  = double(ncread(era5File, 'latitude'));
    eraTime = double(ncread(era5File, 'time'));
    eraDT   = datetime(1900, 1, 1) + hours(eraTime);

    [gridLat, gridLon] = meshgrid(eraLat, eraLon); % [nLon x nLat]
    flatLon = gridLon(:);
    flatLat = gridLat(:);

    rowsOut = {};

    for f = 1:numel(hdfFiles)
        fname = hdfFiles(f).name;
        fpath = fullfile(mwriDir, fname);

        % Parse UTC date/time token YYYYMMDD_HHMM from standard FY-3D filename
        tok = regexp(fname, '(\d{8})_(\d{4})', 'tokens', 'once');
        if isempty(tok)
            warning('Skipping file with unrecognized timestamp: %s', fname);
            continue;
        end
        obsTime = datetime([tok{1}, tok{2}], 'InputFormat', 'yyyyMMddHHmm');
        % Round to nearest hour for ERA5 matching
        if minute(obsTime) > 30
            obsHour = dateshift(obsTime, 'start', 'hour') + hours(1);
        else
            obsHour = dateshift(obsTime, 'start', 'hour');
        end

        [~, tIdx] = min(abs(eraDT - obsHour));
        if abs(hours(eraDT(tIdx) - obsHour)) > 1
            continue;
        end

        % Read MWRI brightness temperatures and apply scale/offset
        btRaw = double(h5read(fpath, '/Calibration/EARTH_OBSERVE_BT_10_to_89GHz'));
        bt    = btRaw * 0.01 + 327.68;

        % Polarization differences (V - H) for 18.7, 23.8, 36.5, and 89 GHz
        dTb18 = bt(:, :, 3)' - bt(:, :, 4)';
        dTb23 = bt(:, :, 5)' - bt(:, :, 6)';
        dTb36 = bt(:, :, 7)' - bt(:, :, 8)';
        dTb89 = bt(:, :, 9)' - bt(:, :, 10)';

        lat = double(h5read(fpath, '/Geolocation/Latitude')');
        lon = double(h5read(fpath, '/Geolocation/Longitude')');
        dem = double(h5read(fpath, '/Calibration/DEM')');

        lat(lat == 65535) = NaN;
        lon(lon == 65535) = NaN;

        inDomain = isfinite(lat) & isfinite(lon) & ...
                   lat > cfg.latRange(1) & lat < cfg.latRange(2) & ...
                   lon > cfg.lonRange(1) & lon < cfg.lonRange(2);
        if ~any(inDomain(:))
            continue;
        end

        mwriPts = [lat(inDomain), lon(inDomain)];
        v18  = dTb18(inDomain);
        v23  = dTb23(inDomain);
        v36  = dTb36(inDomain);
        v89  = dTb89(inDomain);
        vDem = dem(inDomain);

        % Read ERA5 total column water vapor slice (kg/m^2 == mm)
        tcwvSlice = double(ncread(era5File, 'tcwv', [1, 1, tIdx], [Inf, Inf, 1]));
        flatPwv   = tcwvSlice(:);

        % Restrict ERA5 grid points to current swath bounding box
        inBox = flatLat >= min(mwriPts(:, 1)) & flatLat <= max(mwriPts(:, 1)) & ...
                flatLon >= min(mwriPts(:, 2)) & flatLon <= max(mwriPts(:, 2)) & ...
                isfinite(flatPwv);
        if ~any(inBox)
            continue;
        end

        eraPts = [flatLat(inBox), flatLon(inBox)];
        eraPwv = flatPwv(inBox);

        % Nearest-neighbor spatial match
        [nnIdx, nnDist] = knnsearch(mwriPts, eraPts);
        keep = nnDist < cfg.maxDistDeg;
        if ~any(keep)
            continue;
        end

        kIdx = nnIdx(keep);
        rowsOut{end+1} = [ ... %#ok<AGROW>
            eraPts(keep, 1), eraPts(keep, 2), ...
            v18(kIdx), v23(kIdx), v36(kIdx), v89(kIdx), ...
            vDem(kIdx), eraPwv(keep) ...
        ];
    end

    if isempty(rowsOut)
        allData = zeros(0, 8);
    else
        allData = vertcat(rowsOut{:});
    end

    matched = array2table(allData, 'VariableNames', ...
        {'Lat', 'Lon', 'dTb_18', 'dTb_23', 'dTb_36', 'dTb_89', 'DEM', 'PWV_ERA5'});
end
