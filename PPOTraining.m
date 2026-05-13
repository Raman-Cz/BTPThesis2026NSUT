%% =====================================================
%   PPO TRAINING SCRIPT FOR VSG
% ======================================================

clc; clear; close all;

mdl = 'BTP1withoutVSG';
agentBlock = [mdl '/RL_Agent'];

load_system(mdl)

%% =====================================================
% OBSERVATION & ACTION SPECS
% ======================================================

obsInfo = rlNumericSpec([3 1]);   % 3 states
actInfo = rlNumericSpec([2 1], ...
    'LowerLimit', -1, ...
    'UpperLimit',  1);

env = rlSimulinkEnv(mdl, agentBlock, obsInfo, actInfo);

numObs = obsInfo.Dimension(1);
numAct = actInfo.Dimension(1);

%% =====================================================
% ACTOR NETWORK (Gaussian Policy - CORRECT VERSION)
% ======================================================

% Shared feature layers
commonLayers = [
    featureInputLayer(numObs,'Normalization','none','Name','state')
    fullyConnectedLayer(128,'Name','fc1')
    reluLayer('Name','relu1')
    fullyConnectedLayer(128,'Name','fc2')
    reluLayer('Name','relu2')
];

% Mean path
meanPath = fullyConnectedLayer(numAct,'Name','mean');

% Standard deviation path
stdPath = [
    fullyConnectedLayer(numAct,'Name','stdFC')
    softplusLayer('Name','std')   % ensures positive std
];

% Build layer graph
actorLG = layerGraph(commonLayers);
actorLG = addLayers(actorLG, meanPath);
actorLG = addLayers(actorLG, stdPath);

actorLG = connectLayers(actorLG,'relu2','mean');
actorLG = connectLayers(actorLG,'relu2','stdFC');

actor = rlContinuousGaussianActor( ...
    actorLG, ...
    obsInfo, ...
    actInfo, ...
    'ActionMeanOutputNames','mean', ...
    'ActionStandardDeviationOutputNames','std');

%% =====================================================
% CRITIC NETWORK (State-Value Function)
% ======================================================

criticNet = [
    featureInputLayer(numObs,'Normalization','none')
    fullyConnectedLayer(128)
    reluLayer
    fullyConnectedLayer(128)
    reluLayer
    fullyConnectedLayer(1)
];

critic = rlValueFunction(criticNet, obsInfo);

%% =====================================================
% PPO AGENT OPTIONS
% ======================================================

agentOpts = rlPPOAgentOptions( ...
    'SampleTime',0.001, ...
    'DiscountFactor',0.995);

agentOpts.ClipFactor = 0.2;
agentOpts.EntropyLossWeight = 0.01;
agentOpts.ExperienceHorizon = 512;
agentOpts.MiniBatchSize = 128;
agentOpts.NumEpoch = 3;

agent = rlPPOAgent(actor, critic, agentOpts);

%% =====================================================
% TRAINING OPTIONS
% ======================================================

trainOpts = rlTrainingOptions( ...
    'MaxEpisodes',2000, ...
    'MaxStepsPerEpisode',800, ...
    'ScoreAveragingWindowLength',20, ...
    'Verbose',true, ...
    'Plots','training-progress');

%% =====================================================
% SIMULATION SETTINGS
% ======================================================

set_param(mdl,'SimulationMode','accelerator');
set_param(mdl,'FastRestart','on');

%% =====================================================
% TRAIN
% ======================================================

trainingStats = train(agent,env,trainOpts);