function model = train_bpnn_model(X_train, y_train, opts)
%TRAIN_BPNN_MODEL Train a single-hidden-layer BPNN with hidden-node search.
%
%   model = train_bpnn_model(X_train, y_train, opts)
%
%   Implements the BPNN configuration described in Section 3:
%     - Input normalization via mapminmax to [0, 1]
%     - Target normalization via mapminmax to [-1, 1]
%     - Transfer functions: 'tansig' (hidden) and 'purelin' (output)
%     - Training algorithm: Levenberg-Marquardt ('trainlm')
%     - Hyperparameters: epochs = 1000, lr = 0.01, goal = 1e-6
%     - Hidden neuron grid search: floor(sqrt(m + n)) + a, a = 1..10
%
%   Inputs:
%       X_train - N-by-M matrix of training features (rows = samples)
%       y_train - N-by-1 vector of target PWV values (mm)
%       opts    - Optional struct with fields:
%                   .epochs     (default: 1000)
%                   .lr         (default: 0.01)
%                   .goal       (default: 1e-6)
%                   .searchRange (default: 1:10)
%                   .seed       (default: 42)
%                   .verbose    (default: true)
%
%   Output:
%       model   - Struct containing trained network, normalization structs,
%                 selected hidden neuron count, and predict function handle.
%
%   License: MIT

    if nargin < 3 || isempty(opts), opts = struct(); end
    if ~isfield(opts, 'epochs'),      opts.epochs      = 1000;  end
    if ~isfield(opts, 'lr'),          opts.lr          = 0.01;  end
    if ~isfield(opts, 'goal'),        opts.goal        = 1e-6;  end
    if ~isfield(opts, 'searchRange'), opts.searchRange = 1:10;  end
    if ~isfield(opts, 'seed'),        opts.seed        = 42;    end
    if ~isfield(opts, 'verbose'),     opts.verbose     = true;  end

    % Transpose to MATLAB Neural Network convention (features-by-samples)
    P_train = double(X_train');
    T_train = double(y_train(:)');

    % Normalize inputs to [0, 1] and targets to [-1, 1]
    [Pn, inputPS]  = mapminmax(P_train, 0, 1);
    [Tn, outputPS] = mapminmax(T_train, -1, 1);

    inputNum  = size(P_train, 1);
    outputNum = size(T_train, 1);
    baseNodes = floor(sqrt(inputNum + outputNum));
    candidates = baseNodes + opts.searchRange;

    bestMSE   = inf;
    bestNodes = candidates(1);
    bestNet   = [];

    if opts.verbose
        fprintf('BPNN hidden-node search: m=%d, n=%d, candidates=%d..%d\n', ...
                inputNum, outputNum, candidates(1), candidates(end));
    end

    for h = candidates
        rng(opts.seed, 'twister');
        net = build_network(h, opts);
        [net, tr] = train(net, Pn, Tn);
        if isfield(tr, 'best_vperf') && isfinite(tr.best_vperf)
            perfVal = tr.best_vperf;
        else
            predNorm = net(Pn);
            perfVal = mean((Tn - predNorm) .^ 2);
        end

        if opts.verbose
            fprintf('  Hidden nodes = %2d | Normalized val MSE = %.6f\n', h, perfVal);
        end

        if perfVal < bestMSE
            bestMSE   = perfVal;
            bestNodes = h;
            bestNet   = net;
        end
    end

    if opts.verbose
        fprintf('Selected hidden nodes = %d (best normalized MSE = %.6f)\n', ...
                bestNodes, bestMSE);
    end

    model.net         = bestNet;
    model.inputPS     = inputPS;
    model.outputPS    = outputPS;
    model.hiddenNodes = bestNodes;
    model.bestNormMSE = bestMSE;
    model.predict     = @(X_new) predict_bpnn(bestNet, inputPS, outputPS, X_new);
end

function net = build_network(hiddenNodes, opts)
%BUILD_NETWORK Construct a single-hidden-layer Levenberg-Marquardt BPNN.
%   Uses feedforwardnet (modern MATLAB equivalent of legacy newff) with
%   tansig/purelin transfer functions and disabled built-in preprocessing
%   because mapminmax is applied explicitly.

    net = feedforwardnet(hiddenNodes, 'trainlm');
    net.layers{1}.transferFcn = 'tansig';
    net.layers{2}.transferFcn = 'purelin';

    % External mapminmax normalization is handled explicitly
    net.inputs{1}.processFcns  = {};
    net.outputs{2}.processFcns = {};

    net.trainParam.epochs     = opts.epochs;
    net.trainParam.lr         = opts.lr;
    net.trainParam.goal       = opts.goal;
    net.trainParam.showWindow = false;
    net.trainParam.showCommandLine = false;
end

function y_pred = predict_bpnn(net, inputPS, outputPS, X_new)
%PREDICT_BPNN Run inference with saved normalization parameters.
    P_new  = double(X_new');
    Pn_new = mapminmax('apply', P_new, inputPS);
    Tn_hat = net(Pn_new);
    y_pred = mapminmax('reverse', Tn_hat, outputPS)';
end
