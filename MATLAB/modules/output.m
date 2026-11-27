function output(P, G, S, mode)
% Module 4: Visualization, Logging, and Data I/O
%
% Handles result visualization and file saving.
%
% INPUTS:
%   P    : Config struct
%   G    : Geometry struct
%   S    : Simulation result struct (u_history, F_history, etc.)
%   mode (optional) : 'save', 'plot', or 'both' (default)

    if nargin < 4, mode = 'both'; end

    % --- 1. Console Logging ---
    fprintf('Output: Simulation Complete.\n');
    fprintf('        Max Normalized Force: %.4f\n', S.F_max);
    fprintf('        Displacement at Max:  %.4f\n', S.u_at_Fmax);
    fprintf('        (force normalized by N0 = %d fibrils; max F/(N_active fmax) = %.4f)\n', G.N0, max(S.F_history_active));

    % --- 2. Visualization (Plotting) ---
    if strcmpi(mode, 'plot') || strcmpi(mode, 'both')
        plot_results(P, G, S);
    end

    % --- 3. Data Saving ---
    if (strcmpi(mode, 'save') || strcmpi(mode, 'both'))
        save_data(P, G, S);
    end
end

% =========================================================================
% Helper function for plotting
% =========================================================================
function plot_results(P, G, S)
    % Create a fresh figure window
    figure('Name', 'Simulation Results', 'Color', 'w');
    tiledlayout(1, 2, 'TileSpacing', 'compact');
    
    % --- Panel 1: Force-displacement curve ---
    nexttile;
    plot(S.u_history, S.F_history, '-k', 'LineWidth', 2);
    hold on;
    
    % Highlight max point
    plot(S.u_at_Fmax, S.F_max, 'ro', 'MarkerFaceColor', 'r');
    text(S.u_at_Fmax, S.F_max, sprintf('  F_{max}=%.2f', S.F_max), ...
        'VerticalAlignment', 'bottom');
    
    % Scaling law reference (if no defect)
    if P.delta == 0 && P.alpha > 0 && S.Lambda == 0   % defect-free, aligned loading
        F_theory = 1 / sqrt(P.beta);
        yline(F_theory, '--b', 'Theory (1/\surd\beta)');
    end
    
    grid on;
    xlabel('Dimensionless Displacement (u_0 / u_{ref})');
    ylabel('Normalized Force (F/(N_0 f_{max}))');
    title('Force-Displacement Response');
    subtitle(sprintf('\\delta=%.2f, \\alpha=%.2f', P.delta, P.alpha));
    
    % --- Panel 2: defect map ---
    nexttile;
    visualize_topology(G);
    title('Adhesive Topology');
    subtitle(sprintf('Shape: %s | removed fraction: %.1f%%', char(P.shape), G.delta_eff*100));
    
    drawnow;
end

% =========================================================================
% Helper function for topology visualization
% =========================================================================
function visualize_topology(G)
    % Visualizes the active fibrils vs. defects vs. voids
    hold on; axis equal; box on;
    
    % 1. Plot Passive Voids (Grid points that are empty)
    if isfield(G, 'mask_lattice_void') && any(G.mask_lattice_void)
        plot(G.coords(G.mask_lattice_void, 1), ...
             G.coords(G.mask_lattice_void, 2), ...
             '.', 'Color', [0.9 0.9 0.9], 'MarkerSize', 4); 
    end
    
    % 2. Plot Shape Boundary (Passive but valid grid points)
    mask_outside = G.mask_shape & ~G.mask_lattice_void;
    if any(mask_outside)
        plot(G.coords(mask_outside, 1), ...
             G.coords(mask_outside, 2), ...
             '.', 'Color', [0.7 0.7 0.7]);
    end
    
    % 3. Plot Defect Region
    h1 = []; h2 = [];
    if any(G.mask_defect)
        h1 = plot(G.coords(~mask_outside & G.mask_defect & ~G.mask_lattice_void, 1), ...
             G.coords(~mask_outside & G.mask_defect & ~G.mask_lattice_void, 2), ...
             'o', 'Color', 'r', 'MarkerFaceColor', 'r', 'MarkerSize', 4);
    end
    
    % 4. Plot Active Fibrils
    if any(G.mask_active)
        h2 = plot(G.coords(G.mask_active, 1), ...
             G.coords(G.mask_active, 2), ...
             '.', 'Color', 'b', 'MarkerSize', 8);
    end
    
    xlabel('X / a');
    ylabel('Y / a');
    
    % Show legend (only for the groups that exist; labels match the handles)
    hh = [h2 h1]; ll = {};
    if ~isempty(h2), ll{end+1} = 'Active fibril'; end
    if ~isempty(h1), ll{end+1} = 'Defect'; end
    legend(hh, ll, 'Location', 'best');
end

% =========================================================================
% Helper function for data saving
% =========================================================================
function save_data(P, G, S)
    % Determine Filename based on timestamp and parameters
    timestamp = datestr(now, 'yyyy-mm-dd_HH-MM');
    fname = sprintf('Sim_Beta%.1f_Def%.2f_%s.mat', ...
        P.beta, P.delta, timestamp);
    
    % Folder management
    if ~exist('results', 'dir'), mkdir('results'); end
    full_path = fullfile('results', fname);
    
    % Structure data for saving
    Results = struct();
    Results.Config = P;
    Results.Geometry = rmfield(G, 'coords'); % Save space (re-generatable)
    Results.Simulation = S;
    Results.Timestamp = timestamp;
    
    save(full_path, '-struct', 'Results');
    fprintf('Output: Data saved to %s\n', full_path);
end
