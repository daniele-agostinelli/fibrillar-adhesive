function S = solver(P, G, K)
% Module 3: Event-driven quasi-static pull-off.
%
% For a fixed attached set A the response is linear: f(u0) = u0*f_flat + f_tilt.
% Performs the quasi-static pull-off simulation. It advances the prescribed
% displacement (u0) analytically to the exact moment of the next fibril 
% detachment, rather than using fixed time steps. Loop:
%   1. solve for f_flat, f_tilt on A;
%   2. if some fibril is overloaded at the current u0 (avalanche): detach the MOST LOADED one
%      (and its ties) at fixed u0 and re-solve; P.avalanche = 'batch' removes all overloaded fibrils at once;
%   3. otherwise advance u0 to the next detachment, record the pre-event force, and detach.
% The force history stores BOTH the pre-event and the post-avalanche value at each event displacement,
% so that a straight-line plot reproduces the true sawtooth.
%
% INPUTS:
%   P : Config struct containing method, avalanche ('sequential'|'batch'), tol_event (1e-7), pcg_rtol (1e-10), pcg_maxiter (1000), f_c
%   G : Geometry struct (masks and dimensions)
%   K : Kernel struct (Compliance matrix or FFT kernel)
%
% OUTPUT:
%   S : Struct containing simulation history:
%       .u_history  : Vector of displacement steps
%       .F_history  : Vector of total normalized force
%       .F_history_active: Normalized force wrt active fibrils
%       .F_max      : Peak force encountered
%       .u_at_Fmax  : Displacement at peak force
%       other: n_events, n_solves, pcg_iters, pcg_failures, cap_active, f_min_seen, Lambda, terminated_early
%
% OPTIONAL snapshots (P.snapshots = true): the force field f_i/f_max of three
% states is stored in S.snap.(early|peak|drop), each a struct with
%   .u   : displacement u0/u_ref of the state            .F   : normalized force F/(N0 f_max)
%   .f   : [N_grid x 1] f_i/f_max (NaN if the fibril is not attached)       .att : [N_grid x 1] attached mask
% early : state at u0 = P.snap_early (absolute); if empty/NaN, at u0 = P.snap_early_frac (default 1) times
%         the displacement of the first detachment (default: onset of the first detachment)
% peak  : pre-event state of the maximum force
% drop  : pre-event state of the avalanche with the largest force drop AFTER the peak (= peak if none)
% Buckling bound P.f_c only modifies the REPORTED force (equilibrium is not re-solved).
% S.cap_active tells whether the linear solution ever violated it at an event state.

    fprintf('Solver: Starting event-driven loop (%s mode)...\n', P.method);
    tol   = P.tol_event;
    batch = strcmpi(P.avalanche, 'batch');
    f_c   = P.f_c;
    N0 = G.N0; Nact = G.N_active;

    % --- 1. Initialization ---
    mask_attached = ~G.mask_passive; 
    LS = struct('n_solves', 0, 'pcg_iters', [], 'pcg_failures', 0);
    cap_active = false; f_min_seen = Inf; terminated_early = false; in_aval = false;
    f_flat_prev = zeros(G.N_grid, 1); f_tilt_prev = zeros(G.N_grid, 1);

    % Track history
    u = 0; u_hist = 0; F_hist = 0; F_hist_act = 0;

    % Optional snapshots of the force field
    snapOn = isfield(P, 'snapshots') && P.snapshots;
    snap = struct('early', [], 'peak', [], 'drop', []);
    snap_pre = []; snap_Fpk = -Inf; snap_best_drop = 0;
    u_early = NaN; early_frac = 1;
    if snapOn
        if isfield(P, 'snap_early') && ~isempty(P.snap_early), u_early = P.snap_early; end
        if isfield(P, 'snap_early_frac'), early_frac = P.snap_early_frac; end
    end

    % Pre-calculate the TILT component of displacement
    % u_tilt_i = -[ (x_i/d)*Lambda_xz + (y_i/d)*Lambda_yz ]   (see build_tilt_displacement)
    u_tilt= build_tilt_displacement(P, G);

    % Pre-calculate the FLAT component
    u_flat = ones(G.N_grid, 1);

    % Stretch difference between neighboring fibrils / u_ref (Lambda = d~ s tan(theta)); diagnostic
    Lam = hypot(P.Lambda_xz, P.Lambda_yz);
    fprintf('Solver: misalignment Lambda = (d~ s tan theta) = %.4g\n', Lam);

    % Detachment loop continues as long as there are active fibrils remaining
    while any(mask_attached)
        
        % Solve two linear systems and use linear superposition
        % System 1: Response to flat pull (u=1)
        % System 2: Response to fixed tilt (u = u_tilt)
        [Fs, LS] = solve_system(P, G, K, mask_attached, [u_flat, u_tilt], [f_flat_prev, f_tilt_prev], LS);
        f_flat = Fs(:,1); f_tilt = Fs(:,2);
        f_flat_prev = f_flat; f_tilt_prev = f_tilt;
        
        f_cur = u * f_flat + f_tilt;
        fmax = max(f_cur(mask_attached));
        if in_aval      % states visited after the first advance
            fm = min(f_cur(mask_attached)); 
            f_min_seen = min(f_min_seen, fm);
            if isfinite(f_c) && fm < f_c, cap_active = true; end
        end

        % Stable at the current displacement
        if fmax < 1-tol
            if in_aval % stop avalanche: post-detachment force at fixed u0
                u_hist(end+1) = u; 
                F_hist(end+1) = report_force(f_cur, mask_attached, f_c) / N0; 
                F_hist_act(end+1) = report_force(f_cur, mask_attached, f_c) / Nact;
                in_aval = false;
                if snapOn && snap_pre.F - F_hist(end) > snap_best_drop   % largest drop after the peak
                    snap_best_drop = snap_pre.F - F_hist(end); snap.drop = snap_pre;
                end
            end
            % Critical event detection
            % Condition: f_i >= 1
            % f_i = u_bar * f_flat_i + f_tilt_i
            % u_crit_i = (1 - f_tilt_i) / f_flat_i
            critical_disps = inf(G.N_grid, 1);
            % Only consider fibrils where f_flat > 0 (otherwise they can't be pulled off by increasing u)
            valid = mask_attached & (f_flat > eps);
            if ~any(valid) % guard: no fibril can be loaded further
                warning('No attached fibril carries positive flat-pull force: stopping. Check positive definiteness.');
                terminated_early = true;
                break;
            end
            numerator = 1.0 - f_tilt(valid);
            denominator = f_flat(valid);
            critical_disps(valid) = numerator ./ denominator;
            % Find nearest future event
            u_prev = u;
            u = max(min(critical_disps),u);
            if snapOn && isempty(snap.early)   % early state: exact, since f is linear in u0 between events
                if isnan(u_early), u_early = early_frac * u; end
                if u_early >= u_prev && u_early <= u
                    snap.early = make_snap(u_early, u_early * f_flat + f_tilt, mask_attached);
                end
            end
            f_cur = u * f_flat + f_tilt;
            fm = min(f_cur(mask_attached)); 
            f_min_seen = min(f_min_seen, fm);
            if isfinite(f_c) && fm < f_c, cap_active = true; end
            Fs_ = report_force(f_cur, mask_attached, f_c);
            u_hist(end+1) = u; 
            F_hist(end+1) = Fs_ / N0; 
            F_hist_act(end+1) = Fs_ / Nact; % pre-event force
            in_aval = true;
            fmax = max(f_cur(mask_attached));
            if snapOn
                snap_pre = make_snap(u, f_cur, mask_attached); snap_pre.F = F_hist(end);
                if snap_pre.F > snap_Fpk   % new peak: only drops after it count
                    snap_Fpk = snap_pre.F; snap.peak = snap_pre; snap.drop = []; snap_best_drop = 0;
                end
            end
        end
        
        % Detach (at least the most loaded fibril, plus its ties)
        if batch
            sel = mask_attached & (f_cur >= 1 - tol);
        else
            sel = mask_attached & (f_cur >= fmax * (1 - tol));
        end
        mask_attached = mask_attached & ~sel;
    end

    % everything detached: post-avalanche force is zero
    if in_aval && ~any(mask_attached)  
        u_hist(end+1) = u; F_hist(end+1) = 0; F_hist_act(end+1) = 0;
        if snapOn && snap_pre.F > snap_best_drop, snap.drop = snap_pre; end
    end

    % prepare output
    S.u_history = u_hist; S.F_history = F_hist; S.F_history_active = F_hist_act;
    [S.F_max, i_max] = max(F_hist);
    S.u_at_Fmax = u_hist(i_max);
    S.n_events = floor(numel(u_hist) / 2);
    S.n_solves = LS.n_solves; S.pcg_iters = LS.pcg_iters; S.pcg_failures = LS.pcg_failures;
    S.cap_active = cap_active; S.f_min_seen = f_min_seen; S.Lambda = Lam; S.terminated_early = terminated_early;
    if snapOn
        if isempty(snap.drop), snap.drop = snap.peak; end
        if isempty(snap.early), warning('Early snapshot not reached (u0 = %g > last event): S.snap.early is empty.', u_early); end
        for nm = {'early', 'peak', 'drop'}
            s_ = snap.(nm{1});
            if ~isempty(s_)   % store the force field of attached fibrils only, normalized by f_max
                s_.F = report_force(s_.f, s_.att, f_c) / N0;
                f_ = nan(G.N_grid, 1); f_(s_.att) = s_.f(s_.att); s_.f = f_;
                snap.(nm{1}) = s_;
            end
        end
        S.snap = snap;
    end

    fprintf('Solver: Finished. F_max = %.4f (F/N0 fmax) at u = %.4f', S.F_max, S.u_at_Fmax);
    if ~isempty(LS.pcg_iters)
        fprintf(' | PCG iterations: mean %.1f, max %d', mean(LS.pcg_iters), max(LS.pcg_iters));
    end
    fprintf('\n');
    if cap_active
        warning(['Linear solution violates the buckling bound f_c = %g (min f = %.3g) at some event state. ' ...
            'f_c only modifies the REPORTED force: results are approximate.'], f_c, f_min_seen);
    elseif isfinite(f_c)
        fprintf('Solver: buckling bound never violated at event states (min f = %.3g >= f_c): linear solution is exact.\n', f_min_seen);
    end
end


% =========================================================================
% HELPER: state snapshot (raw force field, attached mask)
% =========================================================================
function s = make_snap(u, f, att)
    s = struct('u', u, 'F', NaN, 'f', f, 'att', att);
end

% =========================================================================
% HELPER: reported force (buckling cap is a reporting heuristic only)
% =========================================================================
function Fsum = report_force(f_cur, att, f_c)
    f = f_cur(att);
    if isfinite(f_c), f(f < f_c) = f_c; end
    Fsum = sum(f);
end

% =========================================================================
% HELPER: Tilt displacement vector construction
% =========================================================================
function u_vec = build_tilt_displacement(P, G)
    % G.coords contains centered physical coordinates (0 is at center)
    % u_tilt_i = -[ (x_i/d) Lambda_xz + (y_i/d) Lambda_yz ], shifted by a constant so that
    % max over the initial active set is 0: u0 is the displacement of the first-contact (most stretched) fibril,
    % for any sign of Lambda, any patch shape and any defect position.
    X = G.coords(:,1); Y = G.coords(:,2);          % in units of d
    raw = -(X * P.Lambda_xz + Y * P.Lambda_yz);
    u_vec = raw - max(raw(G.mask_active));
end

% =========================================================================
% HELPER: solve C f = rhs for one or several right-hand sides (columns)
% =========================================================================
function [F, LS] = solve_system(P, G, K, mask_attached, RHS, X0, LS)
    idx = find(mask_attached);
    nrhs = size(RHS, 2);
    F = zeros(G.N_grid, nrhs);
    if strcmpi(P.method, 'Matrix') % Direct matrix inversion - suitable for small N
        [~, pos] = ismember(idx, K.map_active_indices);
        C_sub = K.C_matrix(pos, pos);
        [R, flag] = chol(C_sub);      % one factorization + positive-definiteness test
        if flag ~= 0
            error('solver:notSPD', 'Compliance matrix is not positive definite (Cholesky failed).');
        end
        F(idx, :) = R \ (R' \ RHS(idx, :)); % Solve and map result to full grid
    else     % Solves linear system iteratively using FFT convolution for matrix-vector product.
        n = numel(idx);
        A_fun = @(f) matvec_fft_operator(f, idx, G, K);
        dterm = K.C_fib(idx) + K.alpha_hat * 16/(3*pi);  % Setup preconditioner (diagonal term: fibril compliance + self-term)
        M_fun = @(r) r ./ dterm;                         % Jacobi preconditioner (applies M^{-1})
        % run PCG
        for k = 1:nrhs
            b = RHS(idx, k);            % Setup RHS
            if ~any(b), continue; end   % trivial right-hand side
            [f, flag, relres, iter] = pcg(A_fun, b, P.pcg_rtol,  P.pcg_maxiter, M_fun, [], X0(idx, k));
            LS.pcg_iters(end+1) = iter(end);
            if flag ~= 0
                LS.pcg_failures = LS.pcg_failures + 1;
                warning('PCG did not converge: flag=%d, relres=%.2e, n=%d', flag, relres, n);
            end
            F(idx, k) = f; % Map result to full grid
        end
    end
    LS.n_solves = LS.n_solves + nrhs;
end


function u_out = matvec_fft_operator(f_in, idx_attached, G, K)
    % Expand input vector (active subset) to full grid
    F_grid = zeros(G.N_grid, 1);
    F_grid(idx_attached) = f_in;
    
    % Reshape to 2D for FFT
    F_2D = reshape(F_grid, G.Ny, G.Nx);
    
    % Convolution via FFT
    F_tran = fft2(F_2D, K.N_fft_y, K.N_fft_x);
    U_tran = F_tran .* K.fft_kernel;
    U_2D_padded = ifft2(U_tran);
    
    % Extract valid region (backing layer displacement)
    start_x = G.Nx; end_x = start_x + G.Nx - 1;
    start_y = G.Ny; end_y = start_y + G.Ny - 1;

    % Extract the center chunk corresponding to the physical grid
    U_bl_2D = U_2D_padded(start_y:end_y, start_x:end_x);
    u_bl = real(U_bl_2D(:));
    
    % Add local elasticity (fibril stretching)
    % u_total = u_backing_layer + u_fibril
    % u_fibril = C_fib * f
    u_fib = K.C_fib .* F_grid;
    u_total = K.alpha_hat * u_bl + u_fib;
    
    % Reduce back to active subset
    u_out = u_total(idx_attached);
end
