% Compute the active subspace by sampling the gradient (Alg. 1)

function [normActScores,eigVals,eigVecs,paramList,paramLB,paramUB] = discoverAS_2DToy(data,M,f)

% INPUTS:
% data: comes from generateData function
% M: number of samples used to determine the active subspace
% f: model we are evaluating

% OUTPUTS:
% normActScores: normalized activity scores for all parameters
% eigVals, eigVecs: eigendecomposition of matrix C
% paramList: names of the parameters 
% paramLB, paramUB: bounds on uniform parameter priors


%% GENERAL SETUP
paramList = {'x_1','x_2'};
m = length(paramList); %number of parameters to be estimated
stdBasis = eye(m);

%Parameter setup
paramLB = -1*ones(1,m);
paramUB = ones(1,m);


%% DISCOVER THE ACTIVE SUBSPACE

% Choose value for finite difference step size
h = 1e-3;

for j = 1:M

    % Sample random parameters from N(0,1)
    scaledParams = normrnd(0,1,m,1);

    % Transform parameters onto physical distributions
    trans = normcdf(scaledParams);
    paramVec = paramLB+(paramUB-paramLB).*trans';

    % Compute the base QoI
    output = f(paramVec);
    diff = (data.ydata - output)';
    baseQoI = (diff'*diff); % misfit function (disregard 1/(2*sigma^2))

    for i = 1:m

        % Forward step in parameter i
        parStepSize = h*(paramUB(i)-paramLB(i));
        perturbParams = paramVec+parStepSize*stdBasis(i,:);

        % Compute the forward step QoI
        output = f(perturbParams);
        perturbdiff = (data.ydata - output)';
        perturb_misf_forward = (1/2)*(perturbdiff'*perturbdiff);

        %Approximate derivative using forward finite difference
        gradMat(i,j) = (perturb_misf_forward-baseQoI)/parStepSize;

    end

end


% Compute the eigendecomposition
[eigVecs,eigVals] = eigs(gradMat*gradMat',m);


% Compute activity scores using eigendecomposition
actScoresAllD = zeros(m,1);
for i = 1:m
    actScoresAllD = actScoresAllD+eigVals(i,i)*eigVecs(:,i).^2;
end

% Normalize activity scores to have maximum value of 1
normActScores = actScoresAllD/max(actScoresAllD);


end

