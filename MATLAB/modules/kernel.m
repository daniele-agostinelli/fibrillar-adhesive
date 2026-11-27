function K = kernel(P, G)
% Module 2: Mechanical kernel construction
%
% Constructs the elasticity operators for the simulation.
%
% INPUTS:
%   P : Config struct (physics parameters: d_a, nu, alpha, Lambda_xz, Lambda_yz, ...)
%   G : Geometry struct (coords, masks, grid dimensions)
%
% OUTPUT K struct:
%   .alpha_hat  : alpha*(1-nu)*p*d_a/n
%   .C_fib      : [N_grid x 1] Vector of fibril compliances
%   .C_matrix   : [N_active x N_active] Dense matrix (if Method='Matrix')
%   .fft_kernel : [2Ny x 2Nx] Fourier transform of BL kernel (if Method='FFT')
%   .map_active_indices: map active indices to full grid

    fprintf('Kernel: Building elasticity model using %s method...\n', P.method);
    
    % --- 1. Initialization ---
    SELF = 16 / (3*pi);   % backing-layer self term (uniform traction on a disc of radius a)
    d_a  = P.d_a;
    is_matrix = strcmpi(P.method, 'Matrix');

    idx_active = find(G.mask_active);
    coords_act = G.coords(idx_active, :);
    N_act = G.N_active;
    if strcmpi(P.fib_distr, 'triang')
        p = sqrt(3);
    else
        p = 2;
    end
    K.alpha_hat = P.alpha * (1-P.nu) * p * d_a / P.n;
    K.map_active_indices = idx_active;

    % Misalignment: u_i/u_ref = u0 - [ (x_i/d)*Lambda_xz + (y_i/d)*Lambda_yz ],
    % It is independent of the backing layer (also valid for RBL).

    % --- 2. Base backing-layer operator --
    if is_matrix   % --- 2a. MATRIX MODE: Direct matrix assembly ---
        % For small arrays where exact inversion is feasible
        % Compute pairwise distances
        dx = coords_act(:,1) - coords_act(:,1)';
        dy = coords_act(:,2) - coords_act(:,2)';
        dist = sqrt(dx.^2 + dy.^2);
        C0 = zeros(N_act, N_act);
        % Off-Diagonal: Backing Layer Interaction 1/(d_a * r)
        off = dist > 1e-9;
        C0(off) = 1 ./ (d_a * dist(off));
        % Diagonal: Add Backing Layer Self-Term
        C0(1:N_act+1:end) = SELF;
    else   % --- 2b. FFT MODE: Convolution kernel ---
        % Define kernel grid
        % The kernel must cover the range of relative distances (dx, dy)
        % If grid is N x N, relative distances range from -(N-1) to (N-1)
        Nx = G.Nx; Ny = G.Ny;   % Dimensions from Geometry module
        % Generate kernel coordinate grid (centered at 0)
        [X, Y] = meshgrid(-(Nx-1):Nx-1, -(Ny-1):Ny-1);
        if strcmpi(P.fib_distr, 'triang')
            X_phys = X / 2; Y_phys = Y * sqrt(3)/2;
        else
            X_phys = X; Y_phys = Y;
        end
        % Calculate Green's function
        R_dimless = d_a * sqrt(X_phys.^2 + Y_phys.^2);

        C_kernel = zeros(size(X));

        % Off-center: 1/r
        valid = R_dimless > 1e-9;
        C_kernel(valid) = 1 ./ R_dimless(valid);

        % Center: Singularity correction 16/(3pi)
        C_kernel(Ny, Nx) = SELF;

        % Fourier transform with padding
        K.N_fft_x = 2*Nx; K.N_fft_y = 2*Ny;
        K.fft_kernel = fft2(C_kernel, K.N_fft_y, K.N_fft_x);
    end    

    % --- 3. Fibril compliance (diagonal term), optionally graded ---
    K.C_fib = ones(G.N_grid, 1);

    % Graded stiffness implementation
    if P.GRAD
        fprintf('Kernel: Applying graded stiffness optimization...\n');
        
        % Compute interaction potential 'psi' (sum of 1/r)
        if is_matrix
            psi = sum(C0, 2) - SELF;
        else
            ones_act = zeros(G.N_grid, 1); ones_act(idx_active) = 1;
            u1 = bl_apply(ones_act, G, K);
            psi = u1(idx_active) - SELF;
        end
        % Gradient correction terms
        x_avg = mean(coords_act(:,1)); y_avg = mean(coords_act(:,2));
        correction = K.alpha_hat * (mean(psi) - psi) + ... % Compensation for lack of neighbors (edge effect)
            (P.Lambda_xz * (x_avg - coords_act(:,1)) + ...  % Compensation for tilt/misalignment
             P.Lambda_yz * (y_avg - coords_act(:,2)));
        C_act = 1 + correction;

        % Feasibility: E_f/E_i must be positive (finite, positive E_i)
        c_floor = P.GRAD_Cmin;
        bad = C_act < c_floor;
        if any(bad)
            msg = sprintf(['Graded stiffness infeasible: min(E_f/E_i) = %.3g < %g for %d of %d fibrils ' ...
                '(max(E_f/E_i) = %.3g). Reduce alpha (beta), the misalignment Lambda, or set P.GRAD_clip = true.'], ...
                min(C_act), c_floor, sum(bad), N_act, max(C_act));
            if P.GRAD_clip
                warning([msg ' Clipping: ELS is no longer exact.']);
                C_act = max(C_act, c_floor);
            else
                error('kernel:infeasibleGrading', '%s', msg);
            end
        end
        fprintf('Kernel: graded stiffness E_i/E_f in [%.3g, %.3g]\n', 1/max(C_act), 1/min(C_act));
        K.C_fib(idx_active) = C_act;
    end

    % Zero out stiffness for detached fibrils
    K.C_fib(G.mask_passive) = 0;

    % --- 4. Dense matrix assembly ('Matrix' mode) ---
    if is_matrix
        K.C_matrix = K.alpha_hat * C0 + diag(K.C_fib(idx_active));
    end

end

% =========================================================================
% HELPER (copy from main's file - to sync)
% =========================================================================

function u_bl = bl_apply(F_grid, G, K)
    % Backing-layer displacement of a force field given on the full grid, without the factor alpha_hat:
    % zero-padded FFT convolution with the base kernel (1/r off-centre, 16/(3 pi) at the centre).
    F_2D  = reshape(F_grid, G.Ny, G.Nx);
    U_pad = ifft2(fft2(F_2D, K.N_fft_y, K.N_fft_x) .* K.fft_kernel);
    U_2D  = U_pad(G.Ny:2*G.Ny-1, G.Nx:2*G.Nx-1);
    u_bl  = real(U_2D(:));
end
