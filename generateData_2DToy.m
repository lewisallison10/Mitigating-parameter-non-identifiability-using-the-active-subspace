% Generate random data for 2D toy example analysis using additive noise
% model

function [params, data, noise] = generateData_2DToy(f)

params = [.2 .5]; % set parameter values
noise = normrnd(0,.1,1,5); % generating five measurements using this parameter set
data.ydata = f(params)+noise; % evaluate model and add noise

end
