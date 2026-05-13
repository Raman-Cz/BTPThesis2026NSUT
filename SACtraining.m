%% =====================================================
%   SAC TRAINING SCRIPT FOR VSG
% ======================================================

clc; clear; close all;

mdl = 'BTP1withoutVSG';
agentBlock = [mdl '/RL_Agent'];

load_system(mdl)

%% =====================================================
% OBSERVATION & ACTION SPECS
% ======================================================

obsInfo = rlNumericSpec([3 1]);
actInfo = rlNumericSpec([2 1], ...
    'LowerLimit', -1, ...
    'UpperLimit',  1);

env = rlSimulinkEnv(mdl, agentBlock, obsInfo, actInfo);

numObs = obsInfo.Dimension(1);
numAct = actInfo.Dimension(1);

%% =====================================================
% ACTOR (Gaussian Policy - CORRECT FOR SAC)
% ======================================================

% Shared layers
commonLayers = [
    featureInputLayer(numObs,'Normalization','none','Name','state')
    fullyConnectedLayer(128,'Name','fc1')
    reluLayer('Name','relu1')
    fullyConnectedLayer(128,'Name','fc2')
    reluLayer('Name','relu2')
];

% Mean branch
meanPath = fullyConnectedLayer(numAct,'Name','mean');

% Std branch
stdPath = [
    fullyConnectedLayer(numAct,'Name','stdFC')
    softplusLayer('Name','std')   % ensures positive std
];

% Build graph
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
% CRITIC NETWORK (Twin Q)
% ======================================================

statePath = [
    featureInputLayer(numObs,'Normalization','none','Name','state')
    fullyConnectedLayer(128,'Name','stateFC1')
    reluLayer('Name','stateRelu1')
    fullyConnectedLayer(128,'Name','stateFC2')];

actionPath = [
    featureInputLayer(numAct,'Normalization','none','Name','action')
    fullyConnectedLayer(128,'Name','actionFC1')];

commonPath = [
    additionLayer(2,'Name','add')
    reluLayer('Name','reluCommon')
    fullyConnectedLayer(128,'Name','fcCommon')
    reluLayer('Name','reluCommon2')
    fullyConnectedLayer(1,'Name','output')];

criticLG = layerGraph(statePath);
criticLG = addLayers(criticLG, actionPath);
criticLG = addLayers(criticLG, commonPath);

criticLG = connectLayers(criticLG,'stateFC2','add/in1');
criticLG = connectLayers(criticLG,'actionFC1','add/in2');

critic1 = rlQValueFunction(criticLG, obsInfo, actInfo);
critic2 = rlQValueFunction(criticLG, obsInfo, actInfo);

%% =====================================================
% SAC AGENT OPTIONS
% ======================================================

agentOpts = rlSACAgentOptions( ...
    'SampleTime',0.001, ...
    'DiscountFactor',0.995);

agentOpts.MiniBatchSize = 128;
agentOpts.ExperienceBufferLength = 1e5;
agentOpts.TargetSmoothFactor = 0.005;

agent = rlSACAgent(actor,[critic1 critic2],agentOpts);

%% =====================================================
% TRAINING OPTIONS
% ======================================================

trainOpts = rlTrainingOptions( ...
    'MaxEpisodes',2000, ...
    'MaxStepsPerEpisode',800, ...
    'ScoreAveragingWindowLength',20, ...
    'Verbose',true, ...
    'Plots','training-progress');

set_param(mdl,'SimulationMode','accelerator');
set_param(mdl,'FastRestart','on');

%% =====================================================
% TRAIN
% ======================================================

trainingStats = train(agent,env,trainOpts);