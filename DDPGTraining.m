%% =====================================================
%   DDPG TRAINING SCRIPT FOR VSG (STABLE HYBRID MODEL)
% ======================================================

clc;
clear;

mdl = 'BTP1withoutVSG';
agentBlock = [mdl '/RL_Agent'];

load_system(mdl)

Ts = 0.001;

%% =====================================================
% 🔧 SOLVER (CRITICAL FIX)
% =====================================================

set_param(mdl, ...
    'SolverType','Fixed-step', ...
    'Solver','ode3', ...                 % ✅ allows continuous states
    'FixedStep',num2str(Ts), ...
    'StopTime','40');

%% =====================================================
% 🔧 POWERGUI FIX (SAFE)
% =====================================================

pg = find_system(mdl,'Name','powergui');

if ~isempty(pg)
    try
        set_param(pg{1}, ...
            'SimulationType','Discrete', ...
            'SampleTime',num2str(Ts));
    catch
        warning('powergui already configured or not editable');
    end
else
    warning('powergui block not found');
end

%% =====================================================
% 🔧 PWM FIX (ROBUST SEARCH)
% =====================================================

pwmBlocks = find_system(mdl,'MaskType','PWM Generator (Three-phase, Two-level)');

for i = 1:length(pwmBlocks)
    try
        set_param(pwmBlocks{i}, ...
            'SampleTime',num2str(Ts), ...
            'CarrierFreq','200');   % ✅ RL-friendly
    catch
        warning('Could not configure PWM block');
    end
end

%% =====================================================
% 🔧 OPTIONAL: ALIGN DISCRETE BLOCKS
% =====================================================

blocks = find_system(mdl,'Type','Block');

for i = 1:length(blocks)
    try
        st = get_param(blocks{i},'SampleTime');
        if ~strcmp(st,'-1') % skip inherited
            set_param(blocks{i},'SampleTime',num2str(Ts));
        end
    catch
    end
end

%% =====================================================
% OBSERVATION & ACTION SPECS
% =====================================================

obsInfo = rlNumericSpec([3 1]);

actInfo = rlNumericSpec([2 1], ...
    'LowerLimit', -1, ...
    'UpperLimit',  1);

env = rlSimulinkEnv(mdl, agentBlock, obsInfo, actInfo);

numObs = obsInfo.Dimension(1);
numAct = actInfo.Dimension(1);

%% =====================================================
% ACTOR NETWORK
% =====================================================

actorNet = [
    featureInputLayer(numObs,'Normalization','none','Name','state')
    fullyConnectedLayer(128)
    reluLayer
    fullyConnectedLayer(128)
    reluLayer
    fullyConnectedLayer(numAct)
    tanhLayer];

actor = rlContinuousDeterministicActor(actorNet, obsInfo, actInfo);

%% =====================================================
% CRITIC NETWORK (FIXED)
% ======================================================

% State path
statePath = [
    featureInputLayer(numObs,'Normalization','none','Name','state')
    fullyConnectedLayer(128,'Name','state_fc1')
    reluLayer('Name','state_relu1')
    fullyConnectedLayer(128,'Name','state_fc2')
];

% Action path
actionPath = [
    featureInputLayer(numAct,'Normalization','none','Name','action')
    fullyConnectedLayer(128,'Name','action_fc1')
];

% Common path
commonPath = [
    additionLayer(2,'Name','add')
    reluLayer('Name','common_relu1')
    fullyConnectedLayer(128,'Name','common_fc1')
    reluLayer('Name','common_relu2')
    fullyConnectedLayer(1,'Name','output')
];

% Build graph
criticLG = layerGraph();

criticLG = addLayers(criticLG,statePath);
criticLG = addLayers(criticLG,actionPath);
criticLG = addLayers(criticLG,commonPath);

% ✅ Correct connections
criticLG = connectLayers(criticLG,'state_fc2','add/in1');
criticLG = connectLayers(criticLG,'action_fc1','add/in2');

% Final Q output
critic = rlQValueFunction(criticLG, obsInfo, actInfo);

%% =====================================================
% AGENT OPTIONS (STABLE)
% =====================================================

agentOpts = rlDDPGAgentOptions( ...
    'SampleTime',Ts, ...
    'DiscountFactor',0.999);

agentOpts.MiniBatchSize = 128;
agentOpts.ExperienceBufferLength = 5e5;
agentOpts.TargetSmoothFactor = 0.005;

% ✅ IMPORTANT: prevent instability
agentOpts.NoiseOptions.StandardDeviation = 0.1;
agentOpts.NoiseOptions.StandardDeviationDecayRate = 5e-6;

agent = rlDDPGAgent(actor, critic, agentOpts);

%% =====================================================
% TRAINING OPTIONS
% =====================================================

trainOpts = rlTrainingOptions( ...
    'MaxEpisodes',2000, ...
    'MaxStepsPerEpisode',40000, ...
    'ScoreAveragingWindowLength',20, ...
    'Verbose',true, ...
    'Plots','training-progress');

%% =====================================================
% SIMULATION SETTINGS
% =====================================================

set_param(mdl,'SimulationMode','accelerator');
set_param(mdl,'FastRestart','on');

%% =====================================================
% TRAIN
% =====================================================

trainingStats = train(agent, env, trainOpts);

%% =====================================================
% SAVE
% =====================================================

save('DDPG_VSG_Agent.mat','agent','trainingStats');