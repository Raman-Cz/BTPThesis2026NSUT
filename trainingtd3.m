%% =====================================================
%   TD3 TRAINING SCRIPT FOR VSG (R2022a+ CORRECT)
% ======================================================

clc; clear; close all;

mdl = 'BTP1withoutVSG';
agentBlock = [mdl '/RL_Agent'];

load_system(mdl)

%% =====================================================
% OBSERVATION & ACTION SPECS
% ======================================================

obsInfo = rlNumericSpec([3 1]);   % 3 states
actInfo = rlNumericSpec([2 1], ... % 2 actions (ΔJ, ΔD)
    'LowerLimit', -1, ...
    'UpperLimit',  1);

env = rlSimulinkEnv(mdl, agentBlock, obsInfo, actInfo);

numObs = obsInfo.Dimension(1);
numAct = actInfo.Dimension(1);

%% =====================================================
% ACTOR NETWORK (Deterministic Policy)
% ======================================================

actorNet = [
    featureInputLayer(numObs,'Normalization','none','Name','state')
    fullyConnectedLayer(128,'Name','fc1')
    reluLayer('Name','relu1')
    fullyConnectedLayer(128,'Name','fc2')
    reluLayer('Name','relu2')
    fullyConnectedLayer(numAct,'Name','fc3')
    tanhLayer('Name','tanh1')];

actor = rlContinuousDeterministicActor( ...
    actorNet, ...
    obsInfo, ...
    actInfo);

%% =====================================================
% CRITIC NETWORK (Q-Function)
% ======================================================

% State path
statePath = [
    featureInputLayer(numObs,'Normalization','none','Name','state')
    fullyConnectedLayer(128,'Name','stateFC1')
    reluLayer('Name','stateRelu1')
    fullyConnectedLayer(128,'Name','stateFC2')];

% Action path
actionPath = [
    featureInputLayer(numAct,'Normalization','none','Name','action')
    fullyConnectedLayer(128,'Name','actionFC1')];

% Common path
commonPath = [
    additionLayer(2,'Name','add')
    reluLayer('Name','reluCommon')
    fullyConnectedLayer(128,'Name','fcCommon')
    reluLayer('Name','reluCommon2')
    fullyConnectedLayer(1,'Name','output')];

criticNet = layerGraph(statePath);
criticNet = addLayers(criticNet, actionPath);
criticNet = addLayers(criticNet, commonPath);

criticNet = connectLayers(criticNet,'stateFC2','add/in1');
criticNet = connectLayers(criticNet,'actionFC1','add/in2');

critic1 = rlQValueFunction(criticNet, obsInfo, actInfo);
critic2 = rlQValueFunction(criticNet, obsInfo, actInfo);

%% =====================================================
% TD3 AGENT OPTIONS
% ======================================================

agentOpts = rlTD3AgentOptions( ...
    'SampleTime',0.001, ...
    'DiscountFactor',0.995);

agentOpts.MiniBatchSize = 128;
agentOpts.ExperienceBufferLength = 1e5;
agentOpts.TargetSmoothFactor = 0.005;

agentOpts.TargetPolicySmoothModel.StandardDeviation = 0.1;
agentOpts.TargetPolicySmoothModel.LowerLimit = -0.3;
agentOpts.TargetPolicySmoothModel.UpperLimit = 0.3;

agentOpts.ExplorationModel.StandardDeviation = 0.15;
agentOpts.ExplorationModel.StandardDeviationDecayRate = 1e-5;

agent = rlTD3Agent(actor,[critic1 critic2],agentOpts);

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