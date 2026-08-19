function K = kernel(P, G)
% Module 2: Mechanical kernel construction
%
% Constructs the elasticity operators for the simulation.
%
% INPUTS:
%   P : Config struct (contains physics parameters: d_a, nu, alpha, etc.)
%   G : Geometry struct (contains coords, masks, grid dimensions)
%
% OUTPUT:
%   K : Struct containing:
%       .C_fib      : [N_grid x 1] Vector of fibril compliances
%       .C_matrix   : [N_active x N_active] Dense matrix (if Method='Matrix')
%       .fft_kernel : [2Nx x 2Ny] Fourier transform of BL kernel (if Method='FFT')
%       .map_active_indices: map active indices to full grid

    fprintf('Kernel: Building elasticity model using %s method...\n', P.method);

    % --- 1. Effective fibril compliance (diagonal term) ---
    if P.alpha == 0
        h_a_eff = 1.0; % Stiff limit case
    else
        if strcmpi(P.fib_distr, 'triang')
            p = sqrt(3);
        else
            p = 2;
        end
        h_a_eff = (1+P.nu)*P.n/(p*P.alpha*P.d_a);
    end
    % Initialize full vector (including passive points)
    h_a_vec = h_a_eff * ones(G.N_grid, 1);
    % Identify active fibrils
    idx_active = find(G.mask_active);
    coords_act = G.coords(idx_active, :);
    N_act = G.N_active;
    % Graded stiffness implementation
    if P.GRAD
        fprintf('Kernel: Applying graded stiffness optimization...\n');
        
        % Compute interaction potential 'psi' (sum of 1/r)
        % This quantifies how "surrounded" a fibril is.
        dx = coords_act(:,1) - coords_act(:,1)';
        dy = coords_act(:,2) - coords_act(:,2)';
        dist = sqrt(dx.^2 + dy.^2);
        % Avoid division by zero
        dist(1:N_act+1:end) = inf; 
        % Psi = Sum(1/r) normalized by spacing
        psi = sum(1./dist, 2) / P.d_a;
        
        % Gradient correction terms
        psi_avg = mean(psi);
        x_avg = mean(coords_act(:,1));
        y_avg = mean(coords_act(:,2));
        correction = (1 - P.nu^2) * ( ...
            (psi_avg - psi) + ... % Compensation for lack of neighbors (edge effect)
            P.q * P.d_a * ( ...               % Compensation for tilt/misalignment
                (x_avg - coords_act(:,1)) * tan(P.theta_xz) + ...
                (y_avg - coords_act(:,2)) * tan(P.theta_yz) ));
        h_a_vec(idx_active) = h_a_vec(idx_active) + correction;
    end

    % Zero out stiffness for detached fibrils
    h_a_vec(G.mask_passive) = 0;
    % Convert height to dimensionless compliance C_fib = h_a / (1-nu^2)
    K.C_fib = h_a_vec / (1 - P.nu^2);

    if strcmpi(P.method, 'Matrix')
        % --- 2a. MATRIX MODE: Direct matrix assembly ---
        % For small arrays where exact inversion is feasible
        
        C = zeros(N_act, N_act);  % Initialize Matrix
        C(1:N_act+1:end) = K.C_fib(idx_active); % fib compliance on diagonal

        if ~P.RBL  % If NOT Rigid, add the Backing Layer terms
            % Compute pairwise distances
            dx = coords_act(:,1) - coords_act(:,1)';
            dy = coords_act(:,2) - coords_act(:,2)';
            dist = sqrt(dx.^2 + dy.^2);
                
            % Off-Diagonal: Backing Layer Interaction 1/(d_a * r)
            mask_off_diag = dist > 1e-9;
            C(mask_off_diag) = 1 ./ (P.d_a * dist(mask_off_diag));
        
            % Diagonal: Add Backing Layer Self-Term = 16 / (3*pi)
            bl_self = 16 / (3*pi);
        
            % Add diagonal terms
            C(1:N_act+1:end) = C(1:N_act+1:end) + bl_self;
        end

        K.C_matrix = C;
        K.map_active_indices = idx_active; % To map back to full grid
        
    else
        % --- 2b. FFT MODE: Convolution kernel ---
        
        % Define kernel grid
        % The kernel must cover the range of relative distances (dx, dy)
        % If grid is N x N, relative distances range from -(N-1) to (N-1)
        Nx = G.Nx; Ny = G.Ny; % Dimensions from Geometry module
        
        % Generate kernel coordinate grid (centered at 0)
        [X, Y] = meshgrid(-(Nx-1):Nx-1, -(Ny-1):Ny-1);
        
        if strcmpi(P.fib_distr, 'triang')
            X_phys = X / 2;
            Y_phys = Y * sqrt(3)/2;
        else
            X_phys = X;
            Y_phys = Y;
        end

        C_kernel = zeros(size(X));

        if ~P.RBL % If NOT Rigid, compute the kernel values
            % Calculate Green's function
            R_dimless = P.d_a * sqrt(X_phys.^2 + Y_phys.^2);
        
            % Off-center: 1/r
            mask_valid = R_dimless > 1e-9;
            C_kernel(mask_valid) = 1 ./ R_dimless(mask_valid);
        
            % Center: Singularity correction 16/(3pi)
            C_kernel(Ny, Nx) = 16 / (3*pi);
        end

        % Fourier transform with padding
        K.N_fft_x = 2 * Nx; K.N_fft_y = 2 * Ny;
        K.fft_kernel = fft2(C_kernel, K.N_fft_y, K.N_fft_x);
    end

end
