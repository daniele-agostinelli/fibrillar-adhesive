function S = solver(P, G, K)
% Module 3: Event-driven simulation engine
%
% Performs the quasi-static pull-off simulation. It advances the prescribed
% displacement (u0) analytically to the exact moment of the next fibril 
% detachment, rather than using fixed time steps.
%
% INPUTS:
%   P : Config struct (contains .f_c for buckling, .method for solver type)
%   G : Geometry struct (masks and dimensions)
%   K : Kernel struct (Compliance matrix or FFT kernel)
%
% OUTPUT:
%   S : Struct containing simulation history:
%       .u_history  : Vector of displacement steps
%       .F_history  : Vector of total normalized force
%       .F_max      : Peak force encountered
%       .u_at_Fmax  : Displacement at peak force

    fprintf('Solver: Starting event-driven loop (%s mode)...\n', P.method);

    % --- 1. Initialization ---
    mask_detached = G.mask_passive; 
    
    % Track history
    u_current = 0;
    u_hist = [0];
    F_hist = [0];
    
    % Pre-calculate the TILT component of displacement
    % u_tilt = -x*tan(theta_xz) - y*tan(theta_yz)
    u_tilt_full = build_tilt_displacement(P, G, K);
    
    % Pre-calculate the FLAT component
    u_flat_full = ones(G.N_grid, 1);

    % Detachment loop continues as long as there are active fibrils remaining
    while sum(~mask_detached) > 0
        
        % Identify currently attached fibrils
        mask_attached = ~mask_detached;
        
        % --- 2. Solve two linear systems (superposition) ---
        % System 1: Response to flat pull (u=1)
        % System 2: Response to fixed tilt (u = u_tilt)
        if strcmpi(P.method, 'Matrix')
            f_flat = solve_matrix(K, mask_attached, u_flat_full);
            f_tilt = solve_matrix(K, mask_attached, u_tilt_full);
            % Map back to full grid
            f_flat_full = map_to_full(f_flat, mask_attached, G.N_grid);
            f_tilt_full = map_to_full(f_tilt, mask_attached, G.N_grid);
        else 
            % FFT Mode
            f_flat_full = solve_fft_pcg(G, K, mask_attached, u_flat_full);
            f_tilt_full = solve_fft_pcg(G, K, mask_attached, u_tilt_full);
        end
        
        % --- 3. Critical event detection ---
        % Condition: f_i >= 1
        % f_i = u_bar * f_flat_i + f_tilt_i
        % u_crit_i = (1 - f_tilt_i) / f_flat_i
        
        critical_disps = inf(G.N_grid, 1);
        
        % Only consider fibrils where f_flat > 0 (otherwise they can't be pulled off by increasing u)
        valid_check = mask_attached & (f_flat_full > eps);
        
        numerator = 1.0 - f_tilt_full(valid_check);
        denominator = f_flat_full(valid_check);
        critical_disps(valid_check) = numerator ./ denominator;
        
        % Find nearest future event
        [u_next, ~] = min(critical_disps);
        
        % --- 4. Avalanche handling and state update ---
        % If the predicted next failure is at (or below) the current displacement,
        % the system is unstable. In this case, we detach those fibrils 
        % immediately WITHOUT advancing u0.
        
        tol = 1e-6;
        if u_next <= u_current * (1 + tol)
            % Unstable: Detach immediately and re-solve
            to_detach = mask_attached & (critical_disps <= u_current * (1 + tol));
            mask_detached(to_detach) = true;
                       
            % Skip force calculation and loop again to re-equilibrate
            continue; 
        end
        
        % Stable step: calculate actual forces at new equilibrium
        u_current = u_next;
        f_current = u_current * f_flat_full + f_tilt_full;        
        
        % Handle buckling (if f_c is defined, compressive loads are capped)
        if P.f_c ~= -inf
             % Note: Model assumes f is tension positive. 
             % Compressive force is negative. 
             f_current(f_current < P.f_c) = P.f_c;
        end
        
        % Store Data
        F_total_norm = sum(f_current(mask_attached)) / G.N_active;        
        u_hist(end+1) = u_current;
        F_hist(end+1) = F_total_norm;
        
        % Detach the critical fibril(s) for the next iteration
        to_detach = mask_attached & (critical_disps <= u_next * (1 + tol));
        mask_detached(to_detach) = true;
        
    end
    u_hist(end+1) = u_current+1e-9;
    F_hist(end+1) = 0;

    % Prepare output
    S.u_history = u_hist;
    S.F_history = F_hist;
    [S.F_max, idx_max] = max(F_hist);
    S.u_at_Fmax = u_hist(idx_max);
    
    fprintf('Solver: Finished. F_max = %.4f at u = %.4f\n', S.F_max, S.u_at_Fmax);

end

% =========================================================================
% HELPER: Tilt displacement vector construction
% =========================================================================
function u_vec = build_tilt_displacement(P, G, K)
    % G.coords contains centered physical coordinates (0 is at center)
    % We shift origin to corner/leading edge, i.e.,  
    % the point that touches first is at coordinate 0.
    % This ensures u_prescribed corresponds to the displacement of that edge.
    
    X_phys = G.coords(:,1);
    Y_phys = G.coords(:,2);
    
    % Assuming theta >= 0, the "leading edge" (highest point) is at min(X).
    % Note: If you use negative theta, you might want to shift relative to max(X).
    X_ref = X_phys - min(X_phys); 
    Y_ref = Y_phys - min(Y_phys);
    
    % Calculate tilt based on this corner-referenced system
    u_vec = - P.d_a * P.q * K.alpha_hat * (X_ref * tan(P.theta_xz) + Y_ref * tan(P.theta_yz));
end

function f_full = map_to_full(f_sub, mask, N)
    f_full = zeros(N, 1);
    f_full(mask) = f_sub;
end

% =========================================================================
% HELPER: Direct matrix solver (small N)
% =========================================================================
function f_active = solve_matrix(K, mask_attached, u_unit_full)
    % K.map_active_indices maps the small matrix indices to the full grid indices.
    % We need to find the subset of the originally active fibrils that are 
    % currently attached.
    % Note: K.C_matrix is sized [N_original_active x N_original_active]
    %       mask_attached is size [N_grid x 1]
    % We intersect the current mask with the original active map
    % and create a logical vector size of original active set
    active_fib = ismember(K.map_active_indices, find(mask_attached));
    
    % Extract sub-matrix
    C_sub = K.C_matrix(active_fib, active_fib);
    
    % Extract RHS (Displacement)
    % Get grid indices of current attached fibrils
    grid_idx_attached = K.map_active_indices(active_fib);
    u_sub = u_unit_full(grid_idx_attached);
    
    % Solve with warning off for ill-conditioning near detachment
    warning('off', 'MATLAB:nearlySingularMatrix');
    f_active = C_sub \ u_sub;
    warning('on', 'MATLAB:nearlySingularMatrix');
end

% =========================================================================
% HELPER: FFT-PCG solver (large N)
% =========================================================================
function f_full = solve_fft_pcg(G, K, mask_attached, u_unit_full)
    % Solves linear system iteratively using FFT convolution for matrix-vector product.
    
    % Setup RHS
    b = u_unit_full(mask_attached);
    
    % Setup Linear Operator function A*x
    % The PCG solver "sees" a vector x of size N_attached.
    % Inside the fun, we must expand x to the full grid to convolve.
    A_fun = @(f) matvec_fft_operator(f, mask_attached, G, K);
    
    % Setup preconditioner (diagonal scaling)
    % We use the diagonal term (fibril compliance + self-term)
    % K.C_fib is the fibril compliance.
    diag_term = K.C_fib(mask_attached) + K.alpha_hat * 16/(3*pi);
    M_fun = @(r) r ./ diag_term;
    
    % Run PCG
    [f_iter, flag, relres, ~] = pcg(A_fun, b, 1e-6, 200, M_fun);
    if flag ~= 0, warning('PCG did not converge: flag=%d, relres=%.2e', flag, relres); end
    
    % Map result to full grid
    f_full = zeros(G.N_grid, 1);
    f_full(mask_attached) = f_iter;
end

function u_out = matvec_fft_operator(f_in, mask_attached, G, K)
    % Expand input vector (active subset) to full grid
    F_grid = zeros(G.N_grid, 1);
    F_grid(mask_attached) = f_in;
    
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
    u_total = u_bl + u_fib;
    
    % Reduce back to active subset
    u_out = u_total(mask_attached);
end
