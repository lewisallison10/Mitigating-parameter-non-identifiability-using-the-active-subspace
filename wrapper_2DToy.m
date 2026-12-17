% Wrapper script for 2D toy example

clear all
close all

% Here's our function of interest:
f = @(x) exp(.7*x(1)+.3*x(2));
m = 2; % number of parameters


parNames = {'x_1','x_2'};


% First, generate data using parameter sweep
[params,data,noise] = generateData_2DToy(f);

% Determine the active subspace
M = 10000; % number of gradient samples
[actScores,eigVals,eigVecs,paramList,paramLB,paramUB] = discoverAS_2DToy(data,M,f);

%% Run active subspace calibration at dimension selected by eigenvalue threshold

ASdim = 1; % our example has a 1D active subspace, by construction
Mnum = 5; % number of inactive variable samples for g-hat construction
no_smps = 10000; % number of samples for DRAM chain construction
numChains = 10; % number of chains started at random points from prior

% Calibrate on the 1D active subspace
[xMAP, yMAP, SSE_final_AS, chainAS_y, chainAS_y_pooled, chainAS_x, chainAS_x_pooled, s2AS_pooled, ssAS_pooled, ASresults] = asCalibration_2DToy(data,ASdim,no_smps,Mnum,eigVecs,paramLB,paramUB,f,numChains);


%% Run standard calibrations for comparison

% First run at same dimension as AS
STDdim = ASdim;
[stdMAP, SSE_final_STD, STDchains, STDchains_pooled, STDs2_pooled, STDss_pooled, STDresults] = stdCalibration_2DToy(data,1,no_smps,actScores,f,paramLB,paramUB,numChains);

% Now run in all dimensions
[stdFullMAP, SSE_final_STDfull, STDchainsfull, STDchainsfull_pooled, STDfulls2_pooled, STDfullss_pooled, STDfullResults] = stdCalibration_2DToy(data,2,no_smps,actScores,f,paramLB,paramUB,numChains);



%% Metrics for comparison


stdParams = 1; % for STDred, x1 is the parameter to be estimated

[klAS, klSTDfull, contAS, contSTDfull, essAS, essSTDfull, rhatAS, rhatSTDfull] = deal(zeros(1,m));
[klSTD, contSTD, essSTD, rhatSTD] = deal(nan(1,m));

for i = 1:m
    xAS = reshape(chainAS_x(:,i,:),[],numChains);
    xFull = reshape(STDchainsfull(:,i,:),[],numChains);

    % Effective sample size and split R-hat
    essAS(i) = essChains(xAS);
    essSTDfull(i) = essChains(xFull);
    rhatAS(i) = splitRhat(xAS);
    rhatSTDfull(i) = splitRhat(xFull);

    % KL divergence of the posterior marginal from the uniform prior
    nbins = 30;
    klAS(i) = klFromUniform(xAS, paramLB(i),paramUB(i),nbins);
    klSTDfull(i) = klFromUniform(xFull, paramLB(i), paramUB(i), nbins);

    % Contraction of posterior marginal from the uniform prior
    unifPriorVar = ((paramUB-paramLB).^2)./12;
    contAS(i) = 1 - (var(xAS(:),0,1))./unifPriorVar(i);
    contSTDfull(i) = 1- (var(xFull(:),0,1))./unifPriorVar(i);

    p = find(stdParams==i);
    if ~isempty(p) %this parameter was estimated
        xSTD = reshape(STDchains(:,p,:),[],numChains);
        essSTD(i) = essChains(xSTD);
        rhatSTD(i) = splitRhat(xSTD);
        klSTD(i) = klFromUniform(xSTD, paramLB(i), paramUB(i), nbins);
        contSTD(i) = 1-(var(xSTD(:),0,1))./unifPriorVar(i);
    end
end


% Per-parameter summary for original space
summaryTable = table((1:m).',klAS.',klSTD.',klSTDfull.',contAS.',contSTD.',contSTDfull.',essAS.',essSTD.',essSTDfull.',...
    rhatAS.',rhatSTD.',rhatSTDfull.','VariableNames',{'Param', 'KL_AS','KL_STD','KL_STDfull',...
    'Cont_AS','Cont_STD','Cont_STDfull','ESS_AS','ESS_STD','ESS_STDfull','Rhat_AS','Rhat_STD','Rhat_STDfull'});
disp(summaryTable)


% Metrics on the active variables (AS method only)
[klASy, contASy, essASy, rhatASy] = deal(zeros(1,ASdim));
for k = 1:ASdim
    yk = reshape(chainAS_y(:,k,:),[],numChains);
    essASy(k) = essChains(yk);
    rhatASy(k) = splitRhat(yk);
    klASy(k) = klFromUniform(normcdf(yk), 0, 1, nbins);
    contASy(k) = 1 - (var(yk(:),0,1))./1^2;
end

% Per-parameter summary for rotated space
activeTable = table((1:ASdim).', klASy.',contASy.', essASy.', rhatASy.', ...
    'VariableNames', {'ActiveVar','KL','Contraction','ESS','Rhat'});
disp(activeTable)

%% Method-level summary (main text)
methods = ["AS (active variables y)"; "AS (parameters x)"; ...
    "Standard, reduced"; "Standard, full"];
dimSampled = [ASdim; ASdim; STDdim; m];
maxRhat = [max(rhatASy); max(rhatAS); max(rhatSTD); max(rhatSTDfull)];
minESS  = [min(essASy); min(essAS); min(essSTD); min(essSTDfull)];
aveCont = [mean(contASy); mean(contAS); mean(contSTD,'omitNaN'); mean(contSTDfull)];
SSE     = [SSE_final_AS; SSE_final_AS; SSE_final_STD; SSE_final_STDfull];
methodTable = table(methods, dimSampled, maxRhat, minESS, aveCont,SSE, ...
    'VariableNames', {'Method','DimSampled','MaxRhat','MinESS','MeanContraction','SSE'});
disp(methodTable);

%% Print finalized parameter values:

% Posterior quantiles
q = [2.5 50 97.5];
qAS = prctile(chainAS_x_pooled,q,1);
qSTDfull = prctile(STDchainsfull_pooled,q,1);
qSTD = nan(length(q),m);
qSTD(:,stdParams) = prctile(STDchains_pooled,q,1);

% Point estimates
ptAS = xMAP(:).';
ptSTD = stdMAP(:).';
ptSTDfull = stdFullMAP(:).';

fmtCI = @(Q,i) sprintf('%.3g [%.3g, %.3g]', Q(2,i), Q(1,i), Q(3,i));
[ciAS, ciSTD, ciSTDfull, priorStr] = deal(strings(m,1));
for i = 1:m
    priorStr(i) = sprintf('[%.3g,%.3g]',paramLB(i),paramUB(i));
    ciAS(i) = fmtCI(qAS,i);
    ciSTDfull(i) = fmtCI(qSTDfull,i);
    if ismember(i,stdParams)
        ciSTD(i) = fmtCI(qSTD,i);
    else
        ciSTD(i) = sprintf('fixed at %.3g',ptSTD(i));
    end
end

estTable = table(string(parNames(:)),priorStr,ptAS.',ciAS,...
    ptSTD.',ciSTD,ptSTDfull.',ciSTDfull, 'VariableNames',{'Param','PriorRange',...
    'AS_point','AS_median_CI','STD_point','STD_median_CI','STDfull_point','STDfull_median_CI'});
disp(estTable)


%% Helper functions

function D = klFromUniform(samples,lb,ub,nbins)

% KL divergence D(posterior || prior) in nats for a uniform(lb,ub) prior
% estimated from posterior samples with a fixed-bin histogram on [lb,ub].

% With B equal bins, each bin has prior mass 1/B, so D = sum_b p_b *
% log(p_b*B), which is 0 when the posterior equals the prior and at most
% log(B).

edges = linspace(lb,ub,nbins+1);
c = histcounts(samples(:),edges);
p = c/sum(c);
nz = p>0;
D = sum(p(nz).*log(p(nz)*nbins));
end


function R = splitRhat(x,rankNormalize)

% Split Gelman-Rubin statistic for one parameter.
% x = NxC matrix, one column per chain 
% rankNormalize - if true (default), use the rank-normalized version of
% Vehtari et al. (2021), which is robust to heavy tails and to the bounded,
% non-Gaussian marginals typical of uniform priors.
% Values near 1 indicate convergence; Vehtari et al. recommend R<1.01

if nargin<2, rankNormalize=true; end
N = size(x,1);
h = floor(N/2);
y = [x(1:h,:),x(N-h+1:N,:)]; % split each chain into two halves

if rankNormalize
    S = numel(y);
    z = norminv((tiedrank(y(:))-3/8)/(S+1/4));
    y = reshape(z,size(y));
end
n = size(y,1);
W = mean(var(y,0,1)); % within chain variance
B = n*var(mean(y,1)); % between chain variance
varPlus = (n-1)/n*W+B/n;
R = sqrt(varPlus/W);

end


function ess = essChains(x)

% Effective sample size for one parameter, summed over chains
% x - N x C matrix, one column per chain. Uses iact from mcmcstat toolbox

ess = 0;
for c = 1:size(x,2)
    ess = ess+size(x,1)/iact(x(:,c));
end

end
