function G = geometry(P)
% Module 1: Geometry and Topology
%
% Generates the grid coordinates and topological masks for the adhesive
%
% INPUTS:
%   P : Config struct (contains problem parameters)
% OUTPUT:
%   G : Geometry struct (contains coords, masks, grid dimensions)
%       G.N0 (fibrils of the defect-free patch, force normalization count)
%       G.delta_eff = 1 - N_active/N0 (actually removed fraction)

    % --- 1. Grid initialization ---
    if strcmpi(P.fib_distr, 'triang')
        % Triangular lattice requires double grid resolution in x
        G.Nx = 2 * P.n;
        Ny = floor(P.n * 2 / sqrt(3)); G.Ny = Ny + mod(Ny,2);
    else
        % Square lattice maps 1:1
        G.Nx = P.n; G.Ny = P.n; 
    end
    
    % Generate the raw integer grid of size Nx x Ny
    [X_grid, Y_grid] = meshgrid(0:G.Nx-1, 0:G.Ny-1);

    % --- 2. Mapping to physical coordinates (centered at 0, units of d) ---
    X_shift = X_grid - (G.Nx-1)/2;
    Y_shift = Y_grid - (G.Ny-1)/2;
    if strcmpi(P.fib_distr, 'triang')
        % Physical X is scaled by 1/2
        % Physical Y is scaled by sqrt(3)/2
        X = X_shift / 2; Y = Y_shift * (sqrt(3)/2);
    else % Square lattice
        X = X_shift; Y = Y_shift;
    end
    % Flatten to vectors
    G.coords = [X(:), Y(:)];
    G.N_grid = numel(X);

    % --- 3. Topological masking ---
    % Lattice mask
    mask_lattice_void = false(size(X_grid));  % All points are valid for square lattice
    if strcmpi(P.fib_distr, 'triang')
        % (row + col) is even (or odd, depending on alignment)
        mask_lattice_void = mod(X_grid + Y_grid, 2) ~= 0;
    end
    G.mask_lattice_void = mask_lattice_void(:);
    % Shape mask
    R = P.n / 2; % adhesive radius
    switch lower(P.shape)
        case 'circ'
            r_sq = G.coords(:,1).^2 + G.coords(:,2).^2;
            G.mask_shape = r_sq > R^2; % True if OUTSIDE
        otherwise % Square
            G.mask_shape = abs(G.coords(:,1)) > R | ...
                           abs(G.coords(:,2)) > R;
    end
    % Number of fibrils of the defect-free patch (normalization count N0)
    G.N0 = sum(~G.mask_lattice_void & ~G.mask_shape);
    % Defect mask
    G.mask_defect = false(G.N_grid, 1);
    if P.delta > 0
        R_d = sqrt(P.delta) * R;
        x_def = P.r_bar(1) * R; 
        y_def = P.r_bar(2) * R; 
        dist_sq = (G.coords(:,1) - x_def).^2 + (G.coords(:,2) - y_def).^2;
        G.mask_defect = dist_sq < R_d^2; % True if INSIDE defect
    end
    % Combine masks: a point is passive if it is a grid void, outside the shape, or a defect
    G.mask_passive = G.mask_lattice_void | G.mask_shape | G.mask_defect;
    G.mask_active  = ~G.mask_passive;
    G.N_active = sum(G.mask_active);
    G.delta_eff = 1 - G.N_active / G.N0;

    fprintf('Geometry: %s Grid (%dx%d) | N0 = %d | Active fibrils: %d | removed fraction delta_eff = %.4f\n', ...
        char(P.fib_distr), G.Nx, G.Ny, G.N0, G.N_active, G.delta_eff);
end
