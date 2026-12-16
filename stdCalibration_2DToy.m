% Calibrate 2D toy example using standard (subset-based) calibration

function [finalParams_full,SSE_final,chains,chain_pooled,s2_pooled,ss_pooled,resultsSTD] = stdCalibration_2DToy(data,dim,no_smps,actScores,f,paramLB,paramUB, numChains)

% INPUTS:
% data: sample data from generateData_2DToy function
% dim: subset dimension
% no_smps: length of MCMC chain
% actScores: activity scores from discoverAS_2DToy function
% f: model to be evaluated
% paramLB, paramUB: bounds on parameter prior distributions
% numChains: number of independent chains to construct

% OUTPUTS:
% finalParams_full: final parameter estimates from calibration
% SSE_final: sum-of-squared error using MAP estimate
% chains: MCMC chains for all estimated parameters
% chain_pooled: pooled MCMC chains for all estimated parameters
% s2_pooled: pooled chain of error variance estimates
% ss_pooled: chain of sum-of-squared errors for each chain candidate
% resultsSTD: results structure from MCMC

% Parameters that are fixed will be fixed at the midpoints of their ranges
fixedVals = paramLB+(paramUB-paramLB)/2;

% Set up parameter structure
[~,actIdx] = sort(actScores,'descend');
estIndex = sort(actIdx(1:dim));
parNames = {'x_1','x_2'};
fixIndex = setdiff(1:length(parNames),estIndex); % these parameters will be fixed

LBe = paramLB(estIndex);
UBe = paramUB(estIndex);
namesE = parNames(estIndex);

% Run Metropolis algorithm for parameters to be estimated
model.ssfun = @(params,data)sse_stdmcmc_2DToy(params, data,fixIndex,fixedVals,estIndex,f);
model.N = sum(isfinite(data.ydata(:)));
options.updatesigma = 1;
options.method = 'dram';
options.waitbar = 0;

chains = zeros(no_smps,dim,numChains);
ssChains = zeros(no_smps,numChains);
s2Chains = zeros(no_smps,numChains);
resultsSTD = {};

parfor c = 1:numChains
    start = LBe+(UBe-LBe).*rand(1,dim);
    par = cell(dim,1);
    for i = 1:dim
        par{i} = {namesE{i},start(i),LBe(i),UBe(i)}; 
    end

    opt = options;
    opt.nsimu = no_smps/2;
    res = mcmcrun(model,data,par,opt);  % burn in 
    opt.nsimu = no_smps;
    [results,ch,s2,ss] = mcmcrun(model,data,par,opt,res); % final run
    chains(:,:,c) = ch;
    s2Chains(:,c) = s2;
    ssChains(:,c) = ss;
    resultsSTD{c} = results;
end

% Pool chains for posterior summaries
pool = @(A) reshape(permute(A,[1 3 2]), [], size(A,2));
chain_pooled = pool(chains);
ss_pooled = ssChains(:);
s2_pooled = s2Chains(:);

% Find the MAP estimate:
[~,misfitIdx] = min(ss_pooled);
finalParams_full = fixedVals;
finalParams_full(estIndex) = chain_pooled(misfitIdx,:);

% Measure the SSE:
output = f(finalParams_full); 
SSE_final = sum((data.ydata-output).^2);

end

%% Helper functions

function SSE = sse_stdmcmc_2DToy(params, data,fixIndex,fixedVals,estIndex,f)

% Append fixed parameters to estimated parameter vector
paramVec(fixIndex) = fixedVals(fixIndex);
paramVec(estIndex) = params;

% Compute the SSE
output = f(paramVec);
SSE = sum((data.ydata-output).^2);

end
