function S = undt_fe_commutator(K, gl_lookup, inside)
%UNDT_FE_COMMUTATOR Discrete Huygens commutator C = K*W - W*K for a node mask.
%
%   S = undt_fe_commutator(K, gl_lookup, inside)
%
%   K         - global stiffness matrix (BristolFE, return_matrices_only)
%   gl_lookup - n_nodes x n_dof global index lookup (0 = unused DoF)
%   inside    - n_nodes x 1 logical mask; W = 1 on every DoF of these nodes
%
%   S.gi - global DoF indices of the support (rows/columns where C ~= 0)
%   S.nd - node of each support DoF;  S.df - its DoF number (1 = x, 2 = y)
%   S.C  - sparse commutator restricted to the support (numel(gi) square)
%
%   Uses (Velichko and Wilcox 2011 equivalent sources, in discrete form):
%   * Incident-field injection. If U is a free-field solution, forces
%     F = C*U on the support DoFs make the FE response equal W*U: the
%     incident field inside the mask and (ideally) nothing outside.
%     Only K appears because BristolFE's explicit solver uses a diagonal
%     (lumped) mass, which commutes with the diagonal W, and the mask must
%     lie where there is no damping.
%   * Far-field projection. For a field u radiated by sources inside the
%     mask, (C*U)' * u = U' * f for any free-field U (discrete reciprocity),
%     so plane-wave U gives the far-field amplitude of u.
%   The mask boundary must not cross a crack, a free surface or a damped
%   (absorbing) element.

w = zeros(size(K, 1), 1);
for d = 1:size(gl_lookup, 2)
    g = gl_lookup(inside, d);
    w(g(g > 0)) = 1;
end
[i, j, v] = find(K);
keep = w(i) ~= w(j);
i = i(keep); j = j(keep); v = v(keep) .* (w(j) - w(i));
S.gi = unique([i; j]);
map = zeros(size(K, 1), 1);
map(S.gi) = 1:numel(S.gi);
S.C = sparse(map(i), map(j), v, numel(S.gi), numel(S.gi));

[nd_all, df_all] = find(gl_lookup > 0);
inv_nd = zeros(size(K, 1), 1); inv_df = inv_nd;
lin = gl_lookup(sub2ind(size(gl_lookup), nd_all, df_all));
inv_nd(lin) = nd_all; inv_df(lin) = df_all;
S.nd = inv_nd(S.gi);
S.df = inv_df(S.gi);
end
