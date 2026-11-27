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
P.n = 25;               % Fibrils along diameter
P.fib_distr = "triang"; % Lattice type: 'square' or 'triang'
P.shape = "circ";       % Adhesive shape: 'circ', 'square'

% Defect location and size
P.delta = 0.2;          % Defect area ratio (Area_defect / Area_total)
P.r_bar = [1, 0.];      % Defect location [rx_bar, ry_bar] (0 = center, 1 = edge)

% Fibril and backing-layer parameters (the model is completely determined by these and the geometry)
P.d_a = 2.5;            % Dimensionless fibril spacing d/a (>= 2)
P.nu = 0.5;             % Poisson's ratio of the backing layer (irrelevant for a rigid backing layer)

% --- BACKING LAYER: choose HOW it is specified with P.BL_input (the unused inputs are ignored and overwritten).
P.BL_input = "beta";    % "beta" : prescribe the effective backing-layer compliance beta >= 1
                        %          (beta = 1: rigid; the pull-off force of a defect-free patch scales as beta^(-1/2))
                        % "alpha": prescribe alpha = (1+nu) (E_f/E)/h~ * n/(p d~) >= 0, i.e. the ratio between the
                        %          fibril stiffness and the backing-layer stiffness (E: backing-layer modulus,
                        %          h~ = h/a, p = 2 or sqrt(3) for square or triangular lattice); 0: rigid,
                        %          large alpha: compliant. Helper: alpha_from_properties(...)
P.beta_target = 1.2;    % used if BL_input = "beta"
P.alpha = 0.151;        % used if BL_input = "alpha" (alpha = 0.151 corresponds to beta = 1.2)
P.RBL = false;          % true: rigid backing layer (E -> infinity). It FORCES alpha = 0, beta = 1 (any BL_input).

% --- MISALIGNMENT: choose HOW it is specified with P.tilt_input (the unused inputs are ignored and overwritten).
P.tilt_input = "Lambda"; % "Lambda": prescribe the signed stretch difference between neighboring fibrils along x / y,
                         %           in units of the critical fibril stretch u_ref:
                         %           Lambda = d~ s tan(theta) = d tan(theta)/u_ref   (0 = aligned loading)
                         %           (independent of the patch size; across a patch of n fibrils: n*Lambda)
                         % "angles": prescribe the misalignment angles (degrees) and the fibril parameter
                         %           s = a/u_ref = pi a^2 E_f/(h~ f_max) = 1/(h~ eps_c); Lambda is then derived.
                         %           (s is not needed if both angles are zero.) Helper: s_from_properties(...)
P.Lambda_xz = 0;        % used if tilt_input = "Lambda"
P.Lambda_yz = 0;
P.theta_xz_deg = 0;     % used if tilt_input = "angles": misalignment angles in DEGREES
P.theta_yz_deg = 0;
P.s = 0.04;             % used if tilt_input = "angles"
P.f_c = 0;              % Buckling bound, used ONLY to cap the reported force (0: slender fibrils, -Inf: no buckling).
                        % S.cap_active tells whether it ever acted; if false the result is exact.
P.GRAD = false;         % Graded stiffness flag (needs E_f/E_i > 0: feasible only up to beta ~ 3.5 for nu = 0.5)

% Solver settings
P.method = "FFT";           % Solver: 'Matrix' or 'FFT'
P.avalanche = 'sequential'; % 'sequential' or 'batch' (faster: removes all overloaded fibrils at once)
P.tol_event = 1e-7;         % relative tolerance for overload detection
P.check_spd = true;         % verify symmetric positive definiteness of the compliance operator
% Additional settings for FFT solver
P.pcg_rtol = 1e-10; 
P.pcg_maxiter = 1000;
% Additional settings for case of graded stiffness
P.GRAD_Cmin = 0.1;          % smallest admissible E_f/E_i; error if violated
P.GRAD_clip = false;        % true: clip E_f/E_i at GRAD_Cmin instead of raising an error (ELS no longer exact)

% =========================================================================
% 1.2. SETUP (derived physics)
% =========================================================================
% Calculate alpha from target beta
% Note: Beta is the compliance parameter driving the scaling law F ~ beta^(-1/2)
P = resolve_params(P);

if P.RBL
    fprintf('Simulating rigid backing layer (RBL: beta=1, alpha=0)...\n');
else
    fprintf('Simulating Beta=%.2f (Alpha=%.3g)...\n', P.beta, P.alpha);
end
fprintf('Misalignment: Lambda = (%.4g, %.4g) per fibril spacing\n', P.Lambda_xz, P.Lambda_yz);


% =========================================================================
% 2. SIMULATION
% =========================================================================
% ---  Module 1: GEOMETRY GENERATION ---
% Generate grid coordinates and apply topological masks
G = geometry(P);

% --- Module 2: KERNEL CONSTRUCTION ---
% Build elasticity matrix or convolution kernel
K = kernel(P, G);
if P.check_spd
    check_spd(P, G, K);   % checks symmetric positive definiteness (PCG / Cholesky)
end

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

% =========================================================================
% HELPERS
% =========================================================================

function P = resolve_params(P)
    % --- Helper: reads the inputs selected by P.BL_input and P.tilt_input and completes P with ALL the derived
    % quantities P.RBL, P.alpha, P.beta, P.beta_target, P.Lambda_xz, P.Lambda_yz.
    % The model uses only alpha (through alpha_hat = alpha (1-nu) p d~ / n= (1-nu^2) (E_f/E)/h~) and Lambda; inputs that are not selected
    % are ignored and overwritten by their derived values, so that there cannot be contradictory inputs.
    %
    % Backing layer  BL_input = "beta"  : P.beta_target >= 1   (alpha obtained by inverting beta(alpha))
    %                BL_input = "alpha" : P.alpha in [0, 100]  (beta obtained from beta(alpha))
    %                alpha = 0 <=> beta = 1 <=> rigid backing layer (E -> infinity). P.RBL = true FORCES this state
    %                (nu is then irrelevant) and a conflicting input is overridden with a warning; conversely,
    %                beta = 1 (alpha = 0) sets P.RBL = true.
    % Misalignment   tilt_input = "Lambda" : P.Lambda_xz, P.Lambda_yz (signed; 0 = aligned)
    %                tilt_input = "angles" : P.theta_xz_deg, P.theta_yz_deg (degrees) and P.s (needed only if an
    %                                        angle is non-zero), with Lambda = d~ s tan(theta)
    % Lambda_xz = d~ s tan(theta_xz) = d tan(theta_xz)/u_ref is the stretch difference between two neighboring fibrils
    % along x, in units of the critical stretch u_ref of a fibril (same for y); s = a/u_ref = pi a^2 E_f/(h~ f_max)
    % and the angles enter only through Lambda. The misalignment is not affected by RBL.

    if P.d_a < 2
        error('d_a = d/a must be >= 2 (fibrils would overlap).');
    end

    % ---------------- backing layer ----------------
    bmax = beta_fun(100);
    switch lower(char(P.BL_input))
        case 'beta'
            bt = P.beta_target;
            if ~(bt >= 1 && bt <= bmax)
                error('beta_target must lie in [1, %.0f].', bmax);
            end
            rbl_in = abs(bt - 1) < 1e-12;
            if rbl_in
                alpha = 0;
            else   % beta(alpha) is increasing: beta(0) = 1, beta(100) ~ 125
                alpha = fzero(@(x) beta_fun(x) - bt, [0, 100]);
            end
            val = bt;
        case 'alpha'
            alpha = P.alpha;
            if ~(isfinite(alpha) && alpha >= 0 && alpha <= 100)
                error('alpha must lie in [0, 100] (alpha = 0: rigid backing layer).');
            end
            rbl_in = abs(alpha) < 1e-12;
            val = alpha;
        otherwise
            error('P.BL_input must be "beta" or "alpha".');
    end
    if P.RBL
        if ~rbl_in
            warning(['RBL = true overrides the backing-layer input (%s = %g): a rigid backing layer means ' ...
                'alpha = 0, beta = 1, and nu is irrelevant.'], char(P.BL_input), val);
        end
        rbl = true;
    else
        rbl = rbl_in;
    end
    if rbl, alpha = 0; end
    P.RBL = rbl;
    P.alpha = alpha;
    P.beta = beta_fun(alpha);
    P.beta_target = P.beta;

    % ---------------- misalignment ----------------
    switch lower(char(P.tilt_input))
        case 'lambda'
            Lxz = P.Lambda_xz; Lyz = P.Lambda_yz;
        case 'angles'
            if ~isfield(P, 'theta_xz_deg') || ~isfield(P, 'theta_yz_deg')
                error('tilt_input = "angles" requires P.theta_xz_deg and P.theta_yz_deg (degrees; 0 = aligned).');
            end
            thx = P.theta_xz_deg; thy = P.theta_yz_deg;
            if ~(isfinite(thx) && isfinite(thy) && abs(thx) < 90 && abs(thy) < 90)
                error('The misalignment angles must be finite and lie in (-90, 90) degrees.');
            end
            if thx ~= 0 || thy ~= 0
                if ~(isfield(P, 's') && isfinite(P.s) && P.s > 0)
                    error('P.s = a/u_ref = pi a^2 E_f/(h~ f_max) > 0 is required when an angle is non-zero.');
                end
                [Lxz, Lyz] = tilt_to_Lambda(P.d_a, P.s, tan(thx*pi/180), tan(thy*pi/180));
            else
                Lxz = 0; Lyz = 0;
            end
        otherwise
            error('P.tilt_input must be "Lambda" or "angles".');
    end
    if ~(isfinite(Lxz) && isfinite(Lyz))
        error('The misalignment Lambda_xz, Lambda_yz must be finite numbers.');
    end
    P.Lambda_xz = Lxz; P.Lambda_yz = Lyz;
end

function [Lxz, Lyz] = tilt_to_Lambda(d_a, s, tan_xz, tan_yz)
    % --- Helper: converts a physical misalignment (tan of the angles; fibril parameter
    % s = a/u_ref = pi a^2 E_f/(h~ f_max)) into the model inputs Lambda = d~ s tan(theta).
    Lxz = d_a * s * tan_xz;
    Lyz = d_a * s * tan_yz;
end

function alpha = alpha_from_properties(n, d_a, nu, Ef_over_E, h_tilde, fib_distr)
    % --- Helper: backing-layer parameter alpha = (1+nu) (E_f/E)/h~ * n/(p d~) from the material/geometric properties
    % (E_f: fibril modulus, E: backing-layer modulus, h~ = h/a fibril aspect ratio, p = 2 / sqrt(3) for a square /
    % triangular lattice). Equivalent: alpha_hat = alpha (1-nu) p d~/n = (1-nu^2) (E_f/E)/h~.
    if nargin < 6, fib_distr = "square"; end
    if strcmpi(fib_distr, 'triang'), p = sqrt(3); else, p = 2; end
    alpha = (1 + nu) * Ef_over_E / h_tilde * n / (p * d_a);
end

function s = s_from_properties(a, E_f, h_tilde, f_max)
    % --- Helper: fibril parameter s = a/u_ref = pi a^2 E_f/(h~ f_max) = 1/(h~ eps_c), with the fibril radius a,
    % modulus E_f, aspect ratio h~ = h/a and maximum (detachment) force f_max (consistent units: s is dimensionless).
    s = pi * a^2 * E_f / (h_tilde * f_max);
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


function lam = check_spd(P, G, K)
    % Verifies that C = diag(C_fib) + alpha_hat*C0 on the INITIAL active set is symmetric positive definite.
    % Every later attached set gives a principal submatrix, so by Cauchy interlacing
    % lambda_min(C_sub) >= lambda_min(C): one check certifies the whole simulation.
    idx = find(G.mask_active); n = numel(idx);
    if strcmpi(P.method, 'Matrix')
        C = K.C_matrix;
        asym = max(max(abs(C - C')));
        lam = min(eig((C + C')/2));
    else
        A_fun = @(f) apply_C(f, idx, G, K);
        x = sin((1:n)'); y = cos(3*(1:n)');          % deterministic probes: x'Ay - y'Ax = 0 if symmetric
        asym = abs(x' * A_fun(y) - y' * A_fun(x)) / (norm(x) * norm(y));
        opts.issym = true; opts.isreal = true; opts.tol = 1e-6;
        lam = eigs(A_fun, n, 1, 'sa', opts);
    end
    ok = (asym < 1e-9) && (lam > 0);
    fprintf('SPD check: asymmetry %.1e, lambda_min = %.4g -> %s\n', asym, lam, ternary(ok));
    if ~ok
        error('check_spd:notSPD', 'Compliance operator is not symmetric positive definite: PCG/Cholesky not applicable.');
    end
end

function out = apply_C(f, idx, G, K)
    F = zeros(G.N_grid, 1); F(idx) = f;
    u = K.alpha_hat * bl_apply(F, G, K) + K.C_fib .* F;
    out = u(idx);
end

function s = ternary(ok)
    if ok, s = 'OK'; else, s = 'FAILED'; end
end

function u_bl = bl_apply(F_grid, G, K)
% Backing-layer displacement of a force field given on the full grid, without the factor alpha_hat:
% zero-padded FFT convolution with the base kernel (1/r off-centre, 16/(3 pi) at the centre).
F_2D  = reshape(F_grid, G.Ny, G.Nx);
U_pad = ifft2(fft2(F_2D, K.N_fft_y, K.N_fft_x) .* K.fft_kernel);
U_2D  = U_pad(G.Ny:2*G.Ny-1, G.Nx:2*G.Nx-1);
u_bl  = real(U_2D(:));
end
