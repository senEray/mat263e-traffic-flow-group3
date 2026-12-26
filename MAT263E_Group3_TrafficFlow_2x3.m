%% =========================================================================
%  ITU - MAT263E Computational Linear Algebra (2026-2027 Fall)
%  Group 3 Project: Traffic Flow and Route-Balance Analysis (2x3 Urban Grid)
%  Members: Eray Şen, Selahattin Demiralp, Enes Gümüş, Rasul Mammadov
% =========================================================================
%  Network: 6 Intersections (A1-A3, B1-B3), 7 Road Segments (x1..x7)
%    x1: A1 <-> A2 (Main Boulevard, 300m / 1.5 min, Cap = 750 veh/h)
%    x2: A2 <-> A3 (Main Boulevard, 300m / 1.5 min, Cap = 750 veh/h)
%    x3: B1 <-> B2 (Main Boulevard, 300m / 1.5 min, Cap = 750 veh/h)
%    x4: B2 <-> B3 (Main Boulevard, 300m / 1.5 min, Cap = 750 veh/h)
%    x5: A1 <-> B1 (Main Boulevard, 250m / 1.2 min, Cap = 750 veh/h)
%    x6: A2  -> B2 (Inner One-Way Street, 250m / 1.8 min, Cap = 300 veh/h, x6 >= 0)
%    x7: A3 <-> B3 (Main Boulevard, 250m / 1.2 min, Cap = 750 veh/h)
%
%  Assumptions: steady state; alpha is an assumed driver preference (it is not
%  derived from the travel times above, which are illustrative only).
%
%  Workflow: Model -> Compute -> Verify -> Compare -> Interpret
% =========================================================================

close all; clear; clc;

%% 1. MODEL PARAMETERS & ROAD CAPACITIES
Q_base     = 1000;   % Origin A1 inflow = Destination B3 outflow (veh/h)
alpha_base = 0.60;   % Route-split preference at A1: x1 / (x1 + x5) = alpha
s_base     = 450;    % Sensor measurement on segment x2 (A2 <-> A3) (veh/h)

road_names = {'x1 (A1-A2)', 'x2 (A2-A3)', 'x3 (B1-B2)', 'x4 (B2-B3)', ...
              'x5 (A1-B1)', 'x6 (A2->B2)', 'x7 (A3-B3)'};
capacities = [750; 750; 750; 750; 750; 300; 750];  % veh/h

%% 2. BUILD MATRICES: RAW NODE-FIRST ORDER vs. REORDERED (NONZERO DIAGONAL)
[A_raw, b_raw] = build_traffic_system_raw(Q_base, alpha_base, s_base);
[A_ord, b_ord] = build_traffic_system_ord(Q_base, alpha_base, s_base);

% Check independent node equations (5 nodes) vs full 6-node incidence matrix
A_nodes_5 = A_raw(1:5, :);
row_B3    = [0, 0, 0, 1, 0, 0, 1];                 % x4 + x7 = Q (dependent)
A_nodes_6 = [A_nodes_5; row_B3];

fprintf('=================================================================\n');
fprintf('  MAT263E GROUP 3 - 2x3 TRAFFIC FLOW & ROUTE-BALANCE ANALYSIS\n');
fprintf('=================================================================\n\n');

fprintf('--- 1. Structural & Rank Analysis (Baseline: Q=%d, alpha=%.2f, s=%d) ---\n', ...
    Q_base, alpha_base, s_base);
fprintf('Rank of 5 node equations (A1..B2)       : %d\n', rank(A_nodes_5));
fprintf('Rank of all 6 node equations (+B3)      : %d  (B3 is linearly dependent!)\n', rank(A_nodes_6));
fprintf('Rank of full 7x7 system (A_ord)         : %d  (Full rank -> unique solution)\n', rank(A_ord));
fprintf('Determinant det(A_ord)                  : %.4f\n', det(A_ord));
fprintf('Condition number cond_inf(A_ord)        : %.4f  (Well-conditioned)\n', cond(A_ord, inf));
fprintf('Zero diagonal entries in A_raw          : %d / 7  (Jacobi/GS cannot start)\n', sum(diag(A_raw) == 0));
fprintf('Naive GE on A_raw                       : zero pivot at step %d\n', first_zero_pivot(A_raw));
fprintf('Zero diagonal entries in A_ord          : %d / 7  (Valid diagonal for iterative test)\n', sum(diag(A_ord) == 0));

% Sensor placement: which single sensor makes the 7x7 system solvable?
rank_sensor = zeros(1, 7);
for j = 1:7
    e_j = zeros(1, 7);  e_j(j) = 1;
    rank_sensor(j) = rank([A_nodes_5; e_j; A_raw(7, :)]);
end
fprintf('Rank with the sensor on x1..x7          : %s\n', mat2str(rank_sensor));
fprintf('  -> x1, x3, x5 are already fixed by the split, so a sensor there adds nothing.\n\n');

%% 3. METHOD-SELECTION RULE: CHOLESKY APPLICABILITY TEST
is_sym = issymmetric(A_ord);
fprintf('--- 2. Method-Selection Check: Cholesky Factorization ---\n');
fprintf('Is A_ord symmetric?                     : %s\n', string(is_sym));
if is_sym
    fprintf('Decision                                : Symmetric; check positive definiteness next.\n');
else
    fprintf('Decision                                : Cholesky is NOT applicable (A is non-symmetric).\n');
end
fprintf('Normal equations (A''*A) alternative     : cond_2 grows from %.2f to %.2f, so LU is preferred.\n\n', ...
    cond(A_ord), cond(A_ord' * A_ord));

%% 4. TWO DIRECT METHODS: GEPP AND PA = LU (FACTORS REUSED WHEN ONLY b CHANGES)
%  Scenarios 1, 3 and 4 share the EXACT same matrix A_ord (alpha = 0.60).
%  Scenario 2 (road closure) has its own 6x6 network; Scenario 5 has a new alpha.
[L, U, P] = lu(A_ord);
lu_fact_err = norm(P*A_ord - L*U, inf);

% Pivoting is needed for A_raw; the reordering already gives A_ord safe pivots
[L_raw, U_raw, P_raw] = lu(A_raw);
x_raw = U_raw \ (L_raw \ (P_raw * b_raw));
x_ord = U \ (L \ (P * b_ord));

% Separate direct method: Gaussian elimination with partial pivoting on [A_raw | b_raw]
[x_ge, n_swaps] = solve_gepp(A_raw, b_raw);

fprintf('--- 3. Direct Methods: GEPP on [A_raw | b_raw] and PA = LU on A_ord ---\n');
fprintf('GEPP row swaps on [A_raw | b_raw]       : %d\n', n_swaps);
fprintf('GEPP residual ||A_raw*x_GE - b||_inf    : %.3e\n', norm(A_raw*x_ge - b_raw, inf));
fprintf('||x_GE - x_LU||_inf                     : %.3e  (two methods, same flows)\n', norm(x_ge - x_ord, inf));
fprintf('Factorization check ||P*A - L*U||_inf   : %.3e\n', lu_fact_err);
fprintf('Row swaps needed for A_raw?             : %s\n', string(~isequal(P_raw, eye(7))));
fprintf('Row swaps needed for A_ord?             : %s  (P = I after reordering)\n', string(~isequal(P, eye(7))));
fprintf('||x(A_raw) - x(A_ord)||_inf             : %.3e  (row order does not change x)\n', norm(x_raw - x_ord, inf));
fprintf('Hand solution: x = [aQ, s, (1-a)Q, Q-s, (1-a)Q, aQ-s, s]\n');

% Road closure (S2): remove x6 from the network and rebuild the equations.
% One loop disappears, so 5 node equations + route split already give a square
% 6x6 system in [x1 x2 x3 x4 x5 x7]. No sensor equation is needed.
[A_6x6, b_6x6]      = build_closure_system(Q_base, alpha_base);
[L_6x6, U_6x6, P_6x6] = lu(A_6x6);
x_6x6     = U_6x6 \ (L_6x6 \ (P_6x6 * b_6x6));
x_closure = [x_6x6(1:5); 0; x_6x6(6)];      % 7-element form with x6 = 0 (table, Figure 1)
s_closure = x_closure(2);                   % sensor reading the closed network predicts

[A_chk, b_chk] = build_traffic_system_ord(Q_base, alpha_base, s_closure);
fprintf('\n--- 4. Side-Street Closure (S2): x6 removed from the network ---\n');
fprintf('Rank of 6x6 system (5 nodes + split)    : %d  (Full rank -> unique, no sensor needed)\n', rank(A_6x6));
fprintf('Residual ||A_6x6*x - b||_inf            : %.3e\n', norm(A_6x6*x_6x6 - b_6x6, inf));
fprintf('Flows x1 = x2 = x7                      : %.1f, %.1f, %.1f\n', x_closure([1 2 7]));
fprintf('Flows x3 = x4 = x5                      : %.1f, %.1f, %.1f\n', x_closure([3 4 5]));
fprintf('Expected sensor reading on x2           : %.1f  (a result of the model, not an input)\n', s_closure);
fprintf('7x7 model with s = %.0f: x6 = %.1f, max difference from the 6x6 flows: %.3e\n', ...
    s_closure, [0 0 0 0 0 1 0]*(A_chk \ b_chk), norm(A_chk \ b_chk - x_closure, inf));

% Define 5 Scenarios: {Name, Q, alpha, s}
%   S2: solved with the 6x6 closure network above; s is its predicted sensor reading
%   S3: Q and s both grow by 30%, so every flow is 1.3 * S1 (linearity check)
%   S4: x6 < 0 shows that Q, alpha, s and the one-way rule conflict; it does
%       not prove that the sensor is the faulty input
scenarios = {
    'S1: Baseline Balanced',     1000, 0.60, 450;
    'S2: Side-Street Closure',   1000, 0.60, s_closure;
    'S3: Rush-Hour Surge (+30%)',1300, 0.60, 585;
    'S4: Inconsistent Sensor',   1000, 0.60, 650;
    'S5: Split Shift (a=0.40)',  1000, 0.40, 300;
};

n_scen = size(scenarios, 1);
X_all  = zeros(7, n_scen);

fprintf('\n--- 5. Verification and Physical Status of All Scenarios ---\n');
fprintf('%-28s | %-11s | %-11s | %-10s | %-18s\n', ...
    'Scenario', '||Ax-b||_inf', '|xLU-xHand|', 'B3 Error*', 'Physical Status');
fprintf('%s\n', repmat('-', 1, 90));

for k = 1:n_scen
    sc_name = scenarios{k, 1};
    Qk      = scenarios{k, 2};
    ak      = scenarios{k, 3};
    sk      = scenarios{k, 4};

    [Ak, bk] = build_traffic_system_ord(Qk, ak, sk);

    if k == 2
        % Closed road: use the consistent 6x6 network (x6 = 0 inserted)
        x_lu = x_closure;
    elseif abs(ak - alpha_base) < 1e-12
        % Reuse precomputed PA = LU in O(n^2) operations!
        yk   = L \ (P * bk);
        x_lu = U \ yk;
    else
        % Matrix A changed (alpha = 0.40) -> recompute PA = LU
        [Lk, Uk, Pk] = lu(Ak);
        yk   = Lk \ (Pk * bk);
        x_lu = Uk \ yk;
    end

    % Independent check: closed-form solution derived by hand (no factorization)
    x_hand = [ak*Qk; sk; (1-ak)*Qk; Qk-sk; (1-ak)*Qk; ak*Qk-sk; sk];
    if k == 2
        res = norm(A_6x6 * x_6x6 - b_6x6, inf);
    else
        res = norm(Ak * x_lu - bk, inf);
    end
    diff_x = norm(x_lu - x_hand, inf);
    b3_err = abs((x_lu(4) + x_lu(7)) - Qk);

    if x_lu(6) < -1e-9
        status_str = sprintf('INFEASIBLE (x6=%.1f)', x_lu(6));
    elseif any(x_lu > capacities + 1e-9)
        status_str = 'CONGESTED (>Cap)';
    elseif any(x_lu >= 0.85 * capacities)
        status_str = 'FEASIBLE (NEAR CAP)';   % 85-100% of capacity, as in the HTML
    else
        status_str = 'FEASIBLE & BALANCED';
    end

    X_all(:, k) = x_lu;
    fprintf('%-28s | %.3e   | %.3e   | %.3e  | %s\n', ...
        sc_name, res, diff_x, b3_err, status_str);
end
fprintf('* B3 is a redundant equation: it checks the arithmetic, not the model.\n');
fprintf('Linearity check ||x_S3 - 1.3*x_S1||_inf : %.3e\n', norm(X_all(:,3) - 1.3*X_all(:,1), inf));

% Print detailed flow table across all 5 scenarios
fprintf('\n--- 6. Computed Road Segment Flows (veh/h) Across All Scenarios ---\n');
fprintf('%-13s | %8s | %8s | %8s | %8s | %8s | %6s\n', ...
    'Road', 'S1 Base', 'S2 Close', 'S3 +30%', 'S4 Incon', 'S5 a=.4', 'Cap');
fprintf('%s\n', repmat('-', 1, 78));
for i = 1:7
    fprintf('%-13s | %8.1f | %8.1f | %8.1f | %8.1f | %8.1f | %6d\n', ...
        road_names{i}, X_all(i,1), X_all(i,2), X_all(i,3), X_all(i,4), X_all(i,5), capacities(i));
end

% Input sensitivity of x6 at the baseline (x6 = alpha*Q - s)
[A_s, b_s] = build_traffic_system_ord(Q_base, alpha_base, 1.05*s_base);
[A_a, b_a] = build_traffic_system_ord(Q_base, alpha_base + 0.01, s_base);
x_s = A_s \ b_s;   x_a = A_a \ b_a;   x6_0 = X_all(6, 1);
fprintf('\nSensitivity: s +5%%        -> x6 changes by %+.1f veh/h (%+.1f%%)\n', x_s(6)-x6_0, 100*(x_s(6)-x6_0)/x6_0);
fprintf('Sensitivity: alpha +0.01  -> x6 changes by %+.1f veh/h (%+.1f%%)\n\n', x_a(6)-x6_0, 100*(x_a(6)-x6_0)/x6_0);

%% 5. DIRECT vs. ITERATIVE COMPARISON (JACOBI & GAUSS-SEIDEL)
tol      = 1e-10;
max_iter = 250;
x0       = zeros(7, 1);

% Regime A: Baseline (alpha = 0.60 -> Convergent)
[A60, b60] = build_traffic_system_ord(1000, 0.60, 450);
x_exact_60 = X_all(:, 1);
[rhoJ_60, rhoGS_60] = compute_spectral_radii(A60);
[xJ_60, itJ_60, errJ_60, convJ_60]    = solve_jacobi(A60, b60, x0, x_exact_60, tol, max_iter);
[xGS_60, itGS_60, errGS_60, convGS_60]= solve_gauss_seidel(A60, b60, x0, x_exact_60, tol, max_iter);

% Regime B: Split Shift (alpha = 0.40 -> Divergent)
[A40, b40] = build_traffic_system_ord(1000, 0.40, 300);
x_exact_40 = X_all(:, 5);
[rhoJ_40, rhoGS_40] = compute_spectral_radii(A40);
[~, itJ_40, errJ_40, convJ_40]        = solve_jacobi(A40, b40, x0, x_exact_40, tol, 40);
[~, itGS_40, errGS_40, convGS_40]     = solve_gauss_seidel(A40, b40, x0, x_exact_40, tol, 40);

fprintf('--- 7. Iterative Method Convergence & Spectral Radius Analysis ---\n');
fprintf('Case A (alpha = 0.60):\n');
fprintf('  Jacobi       : rho(T_J)  = %.4f (%s) | Converged: %d | Iters: %3d | Final ||Ax-b||_inf: %.3e\n', ...
    rhoJ_60, rho_label(rhoJ_60), convJ_60, itJ_60, norm(A60*xJ_60 - b60, inf));
fprintf('  Gauss-Seidel : rho(T_GS) = %.4f (%s) | Converged: %d | Iters: %3d | Final ||Ax-b||_inf: %.3e\n', ...
    rhoGS_60, rho_label(rhoGS_60), convGS_60, itGS_60, norm(A60*xGS_60 - b60, inf));
fprintf('Case B (alpha = 0.40):\n');
fprintf('  Jacobi       : rho(T_J)  = %.4f (%s) | Converged: %d | Error after %2d iters: %.2e\n', ...
    rhoJ_40, rho_label(rhoJ_40), convJ_40, itJ_40, errJ_40(end));
fprintf('  Gauss-Seidel : rho(T_GS) = %.4f (%s) | Converged: %d | Error after %2d iters: %.2e\n', ...
    rhoGS_40, rho_label(rhoGS_40), convGS_40, itGS_40, errGS_40(end));

% The alpha = 0.50 threshold belongs to the equation order, not to the traffic:
% swapping rows 1 and 5 keeps the same solution but reverses the convergence.
swap = [5 2 3 4 1 6 7];
[rhoJ_40s, rhoGS_40s] = compute_spectral_radii(A40(swap, :));
[xJ_40s, itJ_40s, ~, convJ_40s] = solve_jacobi(A40(swap, :), b40(swap), x0, x_exact_40, tol, max_iter);
[rhoJ_60s, ~] = compute_spectral_radii(A60(swap, :));
fprintf('Case B again, with rows 1 and 5 swapped:\n');
fprintf('  Jacobi       : rho(T_J)  = %.4f (%s) | Converged: %d | Iters: %3d | ||x - x_LU||_inf: %.3e\n', ...
    rhoJ_40s, rho_label(rhoJ_40s), convJ_40s, itJ_40s, norm(xJ_40s - x_exact_40, inf));
fprintf('  Gauss-Seidel : rho(T_GS) = %.4f (%s)\n', rhoGS_40s, rho_label(rhoGS_40s));
fprintf('  (The same swap makes alpha = 0.60 diverge: rho(T_J) = %.4f)\n', rhoJ_60s);

%% 6. PARAMETER SWEEP: SPECTRAL RADIUS vs. ROUTE-SPLIT RATIO alpha
alpha_grid = linspace(0.25, 0.85, 61);
rhoJ_sweep  = zeros(size(alpha_grid));
rhoGS_sweep = zeros(size(alpha_grid));

for idx = 1:length(alpha_grid)
    [Atmp, ~] = build_traffic_system_ord(1000, alpha_grid(idx), 450);
    [rhoJ_sweep(idx), rhoGS_sweep(idx)] = compute_spectral_radii(Atmp);
end
ratio = (1 - alpha_grid) ./ alpha_grid;
fprintf('Formula check over %d alpha values (max difference from eig):\n', numel(alpha_grid));
fprintf('  rho(T_J)  = sqrt((1-a)/a) : %.3e\n', max(abs(rhoJ_sweep  - sqrt(ratio))));
fprintf('  rho(T_GS) = (1-a)/a       : %.3e\n\n', max(abs(rhoGS_sweep - ratio)));

%% 7. GENERATE PRESENTATION-READY FIGURES (SAVED AT 300 DPI)
% ---- FIGURE 1: Scenario Flow Comparison & Capacity Thresholds ----
fig1 = figure('Color', 'w', 'Position', [100 100 920 520]);
use_light_theme(fig1);
b_handle = bar(X_all(:, 1:4), 'grouped');
colors1 = [0.15 0.45 0.78; 0.25 0.68 0.50; 0.90 0.55 0.15; 0.82 0.22 0.24];
for c = 1:4
    b_handle(c).FaceColor = colors1(c, :);
end
hold on;
yline(750, '--', 'Main Boulevard Cap (750)', 'Color', [0.3 0.3 0.3], 'LineWidth', 1.2, 'LabelHorizontalAlignment', 'right');
% The 300 veh/h limit applies to x6 only, so draw it over x6 only
plot([5.55 6.45], [300 300], ':', 'Color', [0.7 0.2 0.2], 'LineWidth', 2.2);
text(6, 325, 'x6 Cap (300)', 'Color', [0.7 0.2 0.2], 'HorizontalAlignment', 'center');
text(0.95, 805, '780', 'Color', [0.7 0.35 0.05], 'FontWeight', 'bold', 'HorizontalAlignment', 'left');
text(6.27, -80, '-50', 'Color', [0.82 0.22 0.24], 'FontWeight', 'bold', 'HorizontalAlignment', 'center');
yline(0,   '-',  'Color', 'k', 'LineWidth', 1.0);
grid on; box on;
xticks(1:7); xticklabels(road_names);
ylabel('Traffic Flow (veh/h)', 'FontWeight', 'bold');
title('2x3 Grid Traffic Flows Across Scenarios (S1-S4) & Physical Limits', 'FontWeight', 'bold');
legend(b_handle, {'S1: Baseline (s=450)', 'S2: Closure (x6 removed)', 'S3: Rush Hour +30%', 'S4: Inconsistent Sensor (s=650)'}, ...
    'Location', 'southoutside', 'Orientation', 'horizontal');
ylim([-120 900]);
exportgraphics(fig1, 'fig1_scenario_flows.png', 'Resolution', 300);

% ---- FIGURE 2: Iterative Convergence vs. Divergence (Jacobi & Gauss-Seidel) ----
fig2 = figure('Color', 'w', 'Position', [120 120 980 420]);
use_light_theme(fig2);

subplot(1, 2, 1);
semilogy(1:length(errJ_60), errJ_60, '-o', 'LineWidth', 1.6, 'MarkerSize', 3, 'Color', [0.15 0.45 0.78]); hold on;
semilogy(1:length(errGS_60), errGS_60, '-s', 'LineWidth', 1.6, 'MarkerSize', 3, 'Color', [0.15 0.65 0.40]);
yline(tol, '--k', 'Tolerance (10^{-10})', 'LabelHorizontalAlignment', 'left');
grid on; box on;
xlabel('Iteration k', 'FontWeight', 'bold');
ylabel('||x^{(k)} - x^*||_\infty (veh/h)', 'FontWeight', 'bold');
title(sprintf('Convergent Regime (\\alpha = 0.60)\n\\rho(T_J)=%.3f, \\rho(T_{GS})=%.3f', rhoJ_60, rhoGS_60));
legend({sprintf('Jacobi (%d iters)', itJ_60), sprintf('Gauss-Seidel (%d iters)', itGS_60)}, 'Location', 'northeast');

subplot(1, 2, 2);
semilogy(1:length(errJ_40), errJ_40, '-o', 'LineWidth', 1.6, 'MarkerSize', 4, 'Color', [0.85 0.35 0.15]); hold on;
semilogy(1:length(errGS_40), errGS_40, '-s', 'LineWidth', 1.6, 'MarkerSize', 4, 'Color', [0.75 0.12 0.22]);
grid on; box on;
xlabel('Iteration k', 'FontWeight', 'bold');
ylabel('||x^{(k)} - x^*||_\infty (veh/h)', 'FontWeight', 'bold');
title(sprintf('Divergent Regime (\\alpha = 0.40)\n\\rho(T_J)=%.3f, \\rho(T_{GS})=%.3f', rhoJ_40, rhoGS_40));
legend({'Jacobi (Diverges)', 'Gauss-Seidel (Diverges Faster)'}, 'Location', 'northwest');
exportgraphics(fig2, 'fig2_iterative_convergence.png', 'Resolution', 300);

% ---- FIGURE 3: Spectral Radius Sweep vs. Route-Split Ratio alpha ----
fig3 = figure('Color', 'w', 'Position', [140 140 820 420]);
use_light_theme(fig3);
plot(alpha_grid, rhoJ_sweep,  '-',  'LineWidth', 2.2, 'Color', [0.15 0.45 0.78]); hold on;
plot(alpha_grid, rhoGS_sweep, '--', 'LineWidth', 2.2, 'Color', [0.15 0.65 0.40]);
yline(1.0, ':r', 'Convergence Boundary (\rho = 1)', 'LineWidth', 1.6, 'LabelHorizontalAlignment', 'right');
xline(0.5, ':k', 'Critical Split (\alpha = 0.50)',  'LineWidth', 1.4, 'LabelVerticalAlignment', 'top');
plot([0.40 0.60], [rhoJ_40 rhoJ_60], 'ko', 'MarkerFaceColor', [0.85 0.25 0.25], 'MarkerSize', 7);
plot([0.40 0.60], [rhoGS_40 rhoGS_60], 'ks', 'MarkerFaceColor', [0.15 0.65 0.40], 'MarkerSize', 7);
grid on; box on;
xlabel('Route-Split Preference \alpha = x_1 / (x_1 + x_5)', 'FontWeight', 'bold');
ylabel('Spectral Radius \rho(T)', 'FontWeight', 'bold');
title('Convergence Threshold vs. Route Split \alpha (for the A_{ord} equation order)', 'FontWeight', 'bold');
legend({'Jacobi: \rho(T_J) = \surd((1-\alpha)/\alpha)', ...
        'Gauss-Seidel: \rho(T_{GS}) = (1-\alpha)/\alpha'}, 'Location', 'northeast');
ylim([0 3.2]);
exportgraphics(fig3, 'fig3_spectral_radius_sweep.png', 'Resolution', 300);

% ---- FIGURE 4: Matrix Structure (A_raw vs A_ord) - Why Pivoting Matters ----
fig4 = figure('Color', 'w', 'Position', [160 160 840 380]);
use_light_theme(fig4);
subplot(1, 2, 1);
spy(A_raw, 28); hold on;
for d = 1:7
    if A_raw(d, d) == 0
        plot(d, d, 'rs', 'MarkerSize', 12, 'LineWidth', 2);
    end
end
title('A_{raw}: 5 Zero Diagonals (Red)');
xlabel('Unknowns x_1..x_7'); ylabel('Equations 1..7');

subplot(1, 2, 2);
spy(A_ord, 28); hold on;
for d = 1:7
    plot(d, d, 'gs', 'MarkerSize', 12, 'LineWidth', 1.8);
end
title('A_{ord}: Full Nonzero Diagonal');
xlabel('Unknowns x_1..x_7'); ylabel('Equations 1..7');
exportgraphics(fig4, 'fig4_matrix_structure.png', 'Resolution', 300);

fprintf('All 4 figures saved successfully (300 DPI PNG).\n');

%% =========================================================================
%  LOCAL HELPER FUNCTIONS
% =========================================================================
function [A, b] = build_traffic_system_raw(Q, alpha, s)
    % Natural Node-First Ordering: A1, A2, A3, B1, B2, Sensor(x2), Split(A1)
    A = [
         1,      0,  0,  0,      1,  0,  0;   % 1. Node A1: x1 + x5 = Q
         1,     -1,  0,  0,      0, -1,  0;   % 2. Node A2: x1 - x2 - x6 = 0
         0,      1,  0,  0,      0,  0, -1;   % 3. Node A3: x2 - x7 = 0
         0,      0, -1,  0,      1,  0,  0;   % 4. Node B1: -x3 + x5 = 0
         0,      0,  1, -1,      0,  1,  0;   % 5. Node B2: x3 - x4 + x6 = 0
         0,      1,  0,  0,      0,  0,  0;   % 6. Sensor : x2 = s
       1-alpha,  0,  0,  0, -alpha,  0,  0    % 7. Split  : (1-a)x1 - a*x5 = 0
    ];
    b = [Q; 0; 0; 0; 0; s; 0];
end

function [A, b] = build_traffic_system_ord(Q, alpha, s)
    % Row-Reordered System (Matched to Diagonals x1..x7, det(A) = +1)
    A = [
            1,   0,  0,  0,     1,  0,  0;    % Row 1 (x1): Node A1
            0,   1,  0,  0,     0,  0,  0;    % Row 2 (x2): Sensor x2 = s
            0,   0,  1,  0,    -1,  0,  0;    % Row 3 (x3): Node B1
            0,   0, -1,  1,     0, -1,  0;    % Row 4 (x4): Node B2
      -(1-alpha),0,  0,  0, alpha,  0,  0;    % Row 5 (x5): Route Split at A1
           -1,   1,  0,  0,     0,  1,  0;    % Row 6 (x6): Node A2
            0,  -1,  0,  0,     0,  0,  1     % Row 7 (x7): Node A3
    ];
    b = [Q; s; 0; 0; 0; 0; 0];
end

function [A, b] = build_closure_system(Q, alpha)
    % Network with street x6 closed: unknowns are [x1 x2 x3 x4 x5 x7]
    A = [
         1,      0,  0,  0,      1,  0;   % 1. Node A1: x1 + x5 = Q
         1,     -1,  0,  0,      0,  0;   % 2. Node A2: x1 - x2 = 0
         0,      1,  0,  0,      0, -1;   % 3. Node A3: x2 - x7 = 0
         0,      0, -1,  0,      1,  0;   % 4. Node B1: -x3 + x5 = 0
         0,      0,  1, -1,      0,  0;   % 5. Node B2: x3 - x4 = 0
       1-alpha,  0,  0,  0, -alpha,  0    % 6. Split  : (1-a)x1 - a*x5 = 0
    ];
    b = [Q; 0; 0; 0; 0; 0];
end

function [x, n_swaps] = solve_gepp(A, b)
    % Gaussian elimination with partial pivoting on [A | b], then back substitution
    n = length(b);
    M = [A, b];
    n_swaps = 0;
    for k = 1:n-1
        [~, p] = max(abs(M(k:n, k)));
        p = p + k - 1;
        if p ~= k
            M([k p], :) = M([p k], :);
            n_swaps = n_swaps + 1;
        end
        for i = k+1:n
            M(i, k:end) = M(i, k:end) - (M(i, k) / M(k, k)) * M(k, k:end);
        end
    end
    x = zeros(n, 1);
    for i = n:-1:1
        x(i) = (M(i, end) - M(i, i+1:n) * x(i+1:n)) / M(i, i);
    end
end

function k = first_zero_pivot(A)
    % Step at which elimination WITHOUT row swaps breaks down (0 = never)
    n = size(A, 1);
    for k = 1:n
        if abs(A(k, k)) < 1e-12
            return;
        end
        for i = k+1:n
            A(i, :) = A(i, :) - (A(i, k) / A(k, k)) * A(k, :);
        end
    end
    k = 0;
end

function txt = rho_label(rho)
    if abs(rho - 1) < 1e-9
        txt = '= 1, oscillates';
    elseif rho < 1
        txt = '< 1, converges';
    else
        txt = '> 1, diverges';
    end
end

function use_light_theme(fig)
    % Keeps exported figures white even when MATLAB runs in dark mode.
    % theme() exists from R2025a; older versions are always light.
    try
        theme(fig, 'light');
    catch
    end
end

function [rho_J, rho_GS] = compute_spectral_radii(A)
    D = diag(diag(A));
    L = -tril(A, -1);
    U = -triu(A,  1);
    T_J  = D \ (L + U);
    T_GS = (D - L) \ U;
    rho_J  = max(abs(eig(T_J)));
    rho_GS = max(abs(eig(T_GS)));
end

function [x, iter, err_hist, converged] = solve_jacobi(A, b, x0, x_exact, tol, max_iter)
    x = x0;
    D = diag(A);
    R = A - diag(D);
    err_hist  = zeros(max_iter, 1);
    converged = false;

    for iter = 1:max_iter
        x_new = (b - R * x) ./ D;
        err_hist(iter) = norm(x_new - x_exact, inf);
        if norm(x_new - x, inf) < tol && norm(A*x_new - b, inf) < tol
            x = x_new;
            err_hist = err_hist(1:iter);
            converged = true;
            return;
        end
        x = x_new;
        if norm(x, inf) > 1e8
            err_hist = err_hist(1:iter);
            return;
        end
    end
end

function [x, iter, err_hist, converged] = solve_gauss_seidel(A, b, x0, x_exact, tol, max_iter)
    n = length(b);
    x = x0;
    err_hist  = zeros(max_iter, 1);
    converged = false;

    for iter = 1:max_iter
        x_old = x;
        for i = 1:n
            sigma = A(i, 1:i-1) * x(1:i-1) + A(i, i+1:n) * x_old(i+1:n);
            x(i)  = (b(i) - sigma) / A(i, i);
        end
        err_hist(iter) = norm(x - x_exact, inf);
        if norm(x - x_old, inf) < tol && norm(A*x - b, inf) < tol
            err_hist = err_hist(1:iter);
            converged = true;
            return;
        end
        if norm(x, inf) > 1e8
            err_hist = err_hist(1:iter);
            return;
        end
    end
end