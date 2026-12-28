clc; clear; close all;

%% 1. Load dataset
datasetPath  = fullfile(getenv('USERPROFILE'), 'Desktop', 'Brain tumor classes');
trainingPath = fullfile(datasetPath, 'Training');
testingPath  = fullfile(datasetPath, 'Testing');
assert(isfolder(trainingPath), 'Training folder not found: %s', trainingPath);
assert(isfolder(testingPath),  'Testing folder not found: %s', testingPath);

imdsTrain = imageDatastore(trainingPath, 'IncludeSubfolders', true, 'LabelSource', 'foldernames');
imdsTest  = imageDatastore(testingPath,  'IncludeSubfolders', true, 'LabelSource', 'foldernames');

nTr  = numel(imdsTrain.Files);
nTe  = numel(imdsTest.Files);
nAll = nTr + nTe;
fprintf('Total images: %d\n', nAll);
fprintf('Training: %d (%.1f%%) | Testing: %d (%.1f%%)\n\n', ...
        nTr, 100*nTr/nAll, nTe, 100*nTe/nAll);
disp('Training folder:'); disp(countEachLabel(imdsTrain));
disp('Testing folder:');  disp(countEachLabel(imdsTest));

%% 2. Extract features
tic;
XTrain = computeFeatureMatrix(imdsTrain, 'Training');   yTrain = imdsTrain.Labels;
XTest  = computeFeatureMatrix(imdsTest,  'Testing');    yTest  = imdsTest.Labels;
fprintf('\nFeature vector length: %d\n', size(XTrain, 2));
fprintf('Feature extraction time: %.1f min\n', toc/60);

%% 3. Save features
save('features.mat', 'XTrain', 'yTrain', 'XTest', 'yTest');
disp('Saved features.mat');

% Export for Python (CSV)
writematrix(XTrain, 'X_train.csv');
writematrix(string(yTrain), 'y_train.csv');
writematrix(XTest, 'X_test.csv');
writematrix(string(yTest), 'y_test.csv');
disp('Exported CSV files');

%% ===== Local functions (must stay at the end of the file) =====
function X = computeFeatureMatrix(imds, setName)
    n = numel(imds.Files);
    feats = cell(n, 1);
    for i = 1:n
        feats{i} = extractFeatures(readimage(imds, i));
        if mod(i, 250) == 0 || i == n
            fprintf('%s: %d / %d\n', setName, i, n);
        end
    end
    X = vertcat(feats{:});
end

function f = extractFeatures(img)
    % --- Preprocessing (native resolution, no initial resize) ---
    if size(img, 3) == 3
        gray = rgb2gray(img);
    else
        gray = img;
    end
    denoised = medfilt2(gray, [3 3]);                     % remove noise, keep edges
    enhanced = adapthisteq(denoised, 'ClipLimit', 0.02);  % CLAHE

    % Structuring-element radii scale with image size
    % (equal to 12 and 4 pixels on a 256-pixel image)
    base    = min(size(gray));
    rErode  = max(1, round(base * 12 / 256));
    rDilate = max(1, round(base * 4 / 256));

    % --- Brain ROI ---
    head = imbinarize(denoised, graythresh(denoised) * 0.5);   % Otsu x 0.5
    head = bwareafilt(imfill(head, 'holes'), 1);
    roi  = imerode(head, strel('disk', rErode));
    roi  = bwareafilt(imfill(roi, 'holes'), 1);
    roi  = imdilate(roi, strel('disk', rDilate));
    if ~any(roi(:)), roi = true(size(gray)); end               % fallback

    brain = enhanced;
    brain(~roi) = 0;
    s  = regionprops(roi, 'BoundingBox');
    bb = s(1).BoundingBox;
    brain = imresize(imcrop(brain, bb), [128 128]);            % the only resize
    roi   = imresize(imcrop(roi,   bb), [128 128], 'nearest');

    % --- Texture: GLCM (4 features) ---
    q = ones(128, 128, 'uint8');                   % level 1 = background
    q(roi) = 2 + uint8(floor(double(brain(roi)) / 256 * 31));
    offsets = [0 1; -1 1; -1 0; -1 -1];
    glcm = graycomatrix(q, 'NumLevels', 32, 'GrayLimits', [1 32], ...
                        'Offset', offsets, 'Symmetric', true);
    glcm(1, :, :) = 0;  glcm(:, 1, :) = 0;         % ignore background
    p = graycoprops(glcm, {'Contrast', 'Correlation', 'Energy', 'Homogeneity'});
    glcmFeat = [mean(p.Contrast) mean(p.Correlation) mean(p.Energy) mean(p.Homogeneity)];
    glcmFeat(isnan(glcmFeat)) = 0;

    % --- Intensity statistics (5 features) ---
    v  = double(brain(roi));
    h  = histcounts(v, 0:256);  h = h / sum(h);  h(h == 0) = [];
    ent = -sum(h .* log2(h));
    intFeat = [mean(v) std(v) ent skewness(v) kurtosis(v)];
    intFeat(isnan(intFeat)) = 0;

    % --- LBP texture histogram (59 features) ---
    lbp = extractLBPFeatures(brain, 'CellSize', [128 128], 'Normalization', 'None');
    lbp = lbp / sum(lbp);

    % --- HOG: shape/edge features (324 features) ---
    hog = extractHOGFeatures(brain, 'CellSize', [32 32]);

    % --- Grid statistics: location-aware features (32 features) ---
    nG = 4;  stepG = 128 / nG;
    gridFeat = zeros(1, nG * nG * 2);
    k = 1;
    for r = 1:nG
        for cc = 1:nG
            rows = (r-1)*stepG + 1 : r*stepG;
            cols = (cc-1)*stepG + 1 : cc*stepG;
            patch = brain(rows, cols);
            vals  = double(patch(roi(rows, cols)));
            if isempty(vals), vals = 0; end
            gridFeat(k:k+1) = [mean(vals) std(vals)];
            k = k + 2;
        end
    end

    f = [glcmFeat intFeat lbp hog gridFeat];
end