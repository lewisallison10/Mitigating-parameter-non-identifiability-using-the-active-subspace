% Calibrate 2D toy example on variables defined by the active subspace

function [xMAP, yMAP, SSE_final, chainAS_y, chainAS_y_pooled, chainAS_x, chainAS_x_pooled, s2AS_pooled, ssAS_pooled, resultsAS] = asCalibration_2DToy(data,dim,no_smps,M,eigVecs,paramLB,paramUB,f,numChains)

% INPUTS:
% data: sample data from generateData_2DToy function
% dim: active subspace dimension
% no_smps: length of MCMC chain
% M: number of inactive variable samples for g-hat construction
% eigVecs: eigenvectors from eigendecomposition of matrix C
% paramLB, paramUB: bounds on parameter prior distributions
% f: model to be evaluated
% numChains: number of independent chains to construct

% OUTPUTS:
% xMAP: final parameter estimates from calibration (in x space)
% yMAP: final parameter estimates from calibration (in y space)
% SSE_final: sum-of-squared error using MAP estimate
% chainAS_y: MCMC chains on active variables y
% chainAS_y_pooled: pooled MCMC chains on active variables y
% chainAS_x: MCMC chains on original parameters x
% chainAS_x_pooled: pooled MCMC chains on original parameters x
% s2AS_pooled: pooled chain of error variance estimates
% ssAS_pooled: pooled chain of sum-of-squared errors for each chain candidate
% resultsAS: results structure from MCMC algorithm on active variables y

%% CALIBRATE ON THE ACTIVE SUBSPACE

% Set up directions for active/inactive subspaces
W1 = eigVecs(:,1:dim);
W2 = eigVecs(:,(dim+1):end); 


% Run Metropolis algorithm to get Bayesian posteriors
zSamples = lhsnorm(zeros(1,size(W2,2)), eye(size(W2,2)), M); % generate independent z samples for averaging of misfit
model.ssfun = @(params, data) sse_asmcmc_2DToy(params, data, M, W1, W2,paramLB,paramUB,f,zSamples);
model.N = sum(isfinite(data.ydata(:)));
options.updatesigma = 1;
options.method = 'dram';
options.waitbar = 0;

chainAS_y = zeros(no_smps,dim,numChains);
s2AS = zeros(no_smps,numChains);
ssAS = zeros(no_smps,numChains);
resultsAS = {};

parfor c = 1:numChains % construct chains in parallel

    y0 = randn(1,dim);
    params = cell(1,dim);
    for i = 1:dim
        label = ['y' num2str(i)];
        params{i} = {label,y0(i),[],[],0,1};
    end

    opt = options;
    opt.nsimu = no_smps/2;
    res = mcmcrun(model,data,params,opt); %burn-in period

    opt.nsimu = no_smps;
    [results,chain,s2chain,ss2chain] = mcmcrun(model,data,params,opt,res); %final run

    chainAS_y(:,:,c) = chain;
    s2AS(:,c) = s2chain;
    ssAS(:,c) = ss2chain;
    resultsAS{c} = results;

end

% Transform active variable chains into original parameter space
chainAS_x = zeros(no_smps,size(W1,2)+size(W2,2),numChains);
for c = 1:numChains
    zSamps = normrnd(0, 1, no_smps, size(W2,2));
    xi = chainAS_y(:,:,c)*W1.'+zSamps*W2.';
    chainAS_x(:,:,c) = paramLB + (paramUB-paramLB).*normcdf(xi);
end

% Pool chains for posterior summaries
pool = @(A) reshape(permute(A,[1 3 2]), [], size(A,2));
chainAS_y_pooled = pool(chainAS_y);
chainAS_x_pooled = pool(chainAS_x);
ssAS_pooled = ssAS(:);
s2AS_pooled = s2AS(:);

% Get MAP estimate
nd = numel(data.ydata);
logpost = -0.5*nd*log(ssAS_pooled) - 0.5*sum(chainAS_y_pooled.^2, 2)/1^2;
[~, iMAP] = max(logpost);
yMAP = chainAS_y_pooled(iMAP, :);
xMAP = paramLB+(paramUB-paramLB).*normcdf((yMAP*W1.'));

% Measure the SSE of the final model fit
output = f(xMAP);
SSE_final = sum((data.ydata-output).^2);



end



%% Helper functions

% Compute SSE for calibration
function SSE = sse_asmcmc_2DToy(params, data, M, W1, W2,paramLB,paramUB,f,zSamples)


%For each z, (1) get x = W1y+W2z, feed x into m(x), compute 
% sum-of-squares difference b/w model and data
for i=1:M
    
        % Transform from y to x
        x = W1*params'+W2*zSamples(i,:); 

        % Transform back to physical ranges
        trans = normcdf(x);
        paramVec = paramLB+(paramUB-paramLB).*trans';

        % Compute the SSE, to be minimized
        output = f(paramVec);
        sse(i) = [sum((data.ydata-output).^2)];
        
end

% Average over all M samples of the inactive variables
SSE = mean(sse);


end

