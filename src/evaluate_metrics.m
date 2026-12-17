function metrics = evaluate_metrics(pred, ref)
%EVALUATE_METRICS Compute accuracy metrics matching Eqs. (10)-(11).
%
%   metrics = evaluate_metrics(pred, ref)
%
%   Inputs:
%       pred - Vector of retrieved or calibrated PWV values (mm)
%       ref  - Vector of reference PWV values (ERA5 or GNSS, mm)
%
%   Output:
%       metrics - Struct with fields:
%           .N    - Number of valid sample pairs
%           .RMSE - Root Mean Square Error (mm)
%           .BIAS - Mean bias defined as mean(pred - ref) (mm)
%           .MAE  - Mean Absolute Error (mm)
%           .R    - Pearson correlation coefficient
%
%   License: MIT

    pred = double(pred(:));
    ref  = double(ref(:));

    valid = isfinite(pred) & isfinite(ref);
    pred  = pred(valid);
    ref   = ref(valid);

    diff_val = pred - ref;

    metrics.N    = numel(pred);
    metrics.RMSE = sqrt(mean(diff_val .^ 2));
    metrics.BIAS = mean(diff_val);
    metrics.MAE  = mean(abs(diff_val));

    if metrics.N > 1 && std(pred) > 0 && std(ref) > 0
        c = corrcoef(pred, ref);
        metrics.R = c(1, 2);
    else
        metrics.R = NaN;
    end
end
