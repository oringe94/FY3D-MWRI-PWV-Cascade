function [trainIdx, valIdx] = spatial_farthest_split(coords, trainRatio)
%SPATIAL_FARTHEST_SPLIT Greedy farthest-point spatial station partitioning.
%
%   [trainIdx, valIdx] = spatial_farthest_split(coords, trainRatio)
%
%   Selects ceil(N * trainRatio) stations using an iterative greedy
%   max-min distance strategy so that training stations maximize spatial
%   coverage across the subregion, leaving the remaining stations as an
%   independent spatial validation set.
%
%   Inputs:
%       coords     - N-by-2 matrix of station coordinates [Latitude, Longitude]
%       trainRatio - Fraction of stations assigned to training (default: 0.80)
%
%   Outputs:
%       trainIdx   - Row indices of selected training stations
%       valIdx     - Row indices of independent validation stations
%
%   License: MIT

    if nargin < 2 || isempty(trainRatio)
        trainRatio = 0.80;
    end

    nStations = size(coords, 1);
    if nStations < 2
        error('spatial_farthest_split:TooFewStations', ...
              'At least 2 unique stations are required for spatial splitting.');
    end

    numTrain = min(max(ceil(nStations * trainRatio), 1), nStations - 1);

    % Pairwise Euclidean distance matrix in (lat, lon) space
    distMat = pdist2(coords, coords);

    % Initialize with the first station and greedily add the farthest point
    selected = zeros(1, numTrain);
    selected(1) = 1;
    isSelected = false(nStations, 1);
    isSelected(1) = true;

    for k = 2:numTrain
        candIdx = find(~isSelected);
        minDistToSelected = min(distMat(candIdx, selected(1:k-1)), [], 2);
        [~, bestPos] = max(minDistToSelected);
        nextStation = candIdx(bestPos);
        selected(k) = nextStation;
        isSelected(nextStation) = true;
    end

    trainIdx = selected(:);
    valIdx   = find(~isSelected);
end
