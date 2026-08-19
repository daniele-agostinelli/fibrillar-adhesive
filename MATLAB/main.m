% =========================================================================
% Main script: Fibrillar Adhesive Simulation
% =========================================================================
% This script coordinates the modular architecture to simulate the detachment
% of bio-inspired fibrillar adhesives with defects. Here we also define
% physics and geometry parameters, and simulation mode.
%
% Architecture:
%   1. Geometry : Generate grid, shape masks, and defect masks.
%   2. Kernel   : Construct elasticity matrix or FFT kernel.
%   3. Solver   : Run event-driven detachment loop.
%   4. Output   : Visualize and/or save results.
% =========================================================================

clear; clc; close all;

% Add subfolders to path so functions are visible
addpath('modules');

% =========================================================================
% 1.1 SETUP (user inputs)
% =========================================================================

% --- CONFIGURATION GEOMETRY & PHYSICS ---
P = struct();

% Geometry
P.n = 20;        % Fibrils along diameter
P.theta_xz = 0;  % Misalignment angle
P.theta_yz = 0;
P.fib_distr = "square"; % Lattice type: 'square' or 'triang'
P.shape = "circ";     % Adhesive shape: 'circ', 'square'

% Defect location and size
P.delta = 0.2;          % Defect area ratio (Area_defect / Area_total)
P.r_bar = [1, 0.];      % Defect location [rx_bar, ry_bar] (0 = center, 1 = edge)

% Physical Parameters
P.d_a = 2.5;            % Dimensionless fibril spacing
P.nu = 0.5;             % Poisson's ratio
P.f_c = 0;              % Critical buckling load
P.q = 1;                % Force scale (pi * a^2 * E_star) / f_max
% Rigid backing layer and Graded stiffness: activate only one of the two
P.RBL = false;          % Rigid Backing Layer flag
P.GRAD = false;         % Graded stiffness flag

% Solver settings
P.method = "Matrix";    % Solver: 'Matrix' or 'FFT'
P.beta_target = 1.1;    % Target compliance (beta)

% =========================================================================
% 1.2. SETUP (derived physics)
% =========================================================================
% Calculate alpha from target beta
% Note: Beta is the compliance parameter driving the scaling law F ~ beta^(-1/2)
if P.beta_target == 1
    P.alpha = 0;
else
    % Solve nonlinear relation beta = f(alpha)
    P.alpha = fzero(@(x) beta_fun(x) - P.beta_target, [0, 100]);
end
P.beta = beta_fun(P.alpha);

fprintf('Simulating Beta=%.2f (Alpha=%.2f)...\n', P.beta, P.alpha);

% =========================================================================
% 2. SIMULATION
% =========================================================================
% ---  Module 1: GEOMETRY GENERATION ---
% Generate grid coordinates and apply topological masks
G = geometry(P);

% --- Module 2: KERNEL CONSTRUCTION ---
% Build elasticity matrix or convolution kernel
K = kernel(P, G);

% Run event-driven detachment simulation
if G.N_active > 0
    % --- MODULE 3: SOLVER ---
    % Run the event-driven detachment simulation
    S = solver(P, G, K);
    
    % --- MODULE 4: OUTPUT ---
    % Optional: Plot/save individual run data if needed    
    output(P, G, S, 'plot'); % 'plot', 'save' or 'both'
else
    warning('Defect is too large; no active fibrils remaining.');
end

function b = beta_fun(a)
    % --- Helper: beta-alpha relation ---
    
    % Approx function c(alpha) from Long et al. (2008)
    num = pi^2 * a.^2 + 46.4 * a + 16;
    den = 4 * (a + 4);
    Cf = num ./ den;
    
    % Derivative c'(alpha)
    % D(u/v) = (u'v - uv')/v^2
    num_p = 2*pi^2*a + 46.4;
    den_p = 4;
    Cfp = (num_p .* den - num .* den_p) ./ (den.^2);
    
    % Beta formula: beta = c - (alpha/2)*c' (normalized by pi^2/4)
    b = Cf - a.*Cfp/2; 
end
