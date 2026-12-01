function [mod_cracked, mod_intact, info] = undt_fe_mesh_2d_cracked(bounds, h, cracks, el_types, varargin)
%UNDT_FE_MESH_2D_CRACKED Rectangular CPE3 mesh with straight cracks on constrained edges.
%
%   [mod_cracked, mod_intact, info] = undt_fe_mesh_2d_cracked(bounds, h, cracks, el_types)
%   [...] = undt_fe_mesh_2d_cracked(..., 'exclusion_factor', 0.65)
%
%   bounds   - [x_min x_max y_min y_max] of the rectangular domain (m)
%   h        - target element size (m); the grid spacing is adjusted so that
%              nodes fall exactly on all four domain edges
%   cracks   - cell array of 2x2 matrices [x1 y1; x2 y2], one per straight
%              embedded or surface-breaking crack segment
%   el_types - BristolFE element type list (fn_2d_el_types())
%
%   A regular grid of nodes is triangulated with each crack as a chain of
%   constrained edges (grid points within exclusion_factor*h of a crack are
%   replaced by points on it), so the crack is exactly straight. The
%   intact model is that triangulation; the cracked model is the same mesh
%   split along the cracks by BristolFE's fn_2d_add_crack (traction-free
%   faces, zero opening). Both models therefore share every node and
%   element except the duplicated crack-face nodes, so intact-model
%   subtraction removes geometric arrivals exactly.
%
%   info contains grid spacings, smallest triangle altitude, node/element
%   counts and the verified crack-face node counts.
%
%   Generalises the mesh used in BristolFE/cracked specimen FMC generation
%   (prepare_peng_geometry.m), which was checked there for straightness,
%   length and connectivity.

p = inputParser;
p.addParameter('exclusion_factor', 0.65);
p.parse(varargin{:});
excl = p.Results.exclusion_factor;

xmin = bounds(1); xmax = bounds(2); ymin = bounds(3); ymax = bounds(4);
nx = ceil((xmax - xmin) / h) + 1;
ny = ceil((ymax - ymin) / h) + 1;
xg = linspace(xmin, xmax, nx);
yg = linspace(ymin, ymax, ny);
hx = xg(2) - xg(1); hy = yg(2) - yg(1); hm = max(hx, hy);
[X, Y] = meshgrid(xg, yg);
pts = [X(:), Y(:)];

crack_pts = cell(1, numel(cracks));
for c = 1:numel(cracks)
    a = cracks{c}(1, :); b = cracks{c}(2, :);
    L = norm(b - a); d = (b - a) / L;
    rel = pts - a;
    along = rel * d';
    across = abs(rel(:, 1) * d(2) - rel(:, 2) * d(1));
    pts(across < excl * hm & along > -hm & along < L + hm, :) = [];
    crack_pts{c} = a + linspace(0, 1, ceil(L / hm) + 1)' * (b - a);
end

n0 = size(pts, 1);
constraints = zeros(0, 2);
all_crack = zeros(0, 2);
for c = 1:numel(cracks)
    k = size(crack_pts{c}, 1);
    idx = n0 + size(all_crack, 1) + (1:k)';
    constraints = [constraints; idx(1:end-1), idx(2:end)]; %#ok<AGROW>
    all_crack = [all_crack; crack_pts{c}]; %#ok<AGROW>
end
pts = [pts; all_crack];
tri = delaunayTriangulation(pts, constraints);
assert(size(tri.Points, 1) == size(pts, 1), 'Triangulation added or merged points; check crack geometry.');

base.nds = tri.Points;
base.els = tri.ConnectivityList;
base.el_mat_i = ones(size(base.els, 1), 1);
base.el_typ_i = base.el_mat_i * find(strcmp(el_types, 'CPE3'));
base.el_abs_i = zeros(size(base.els, 1), 1);
mod_intact = base;

mod = base;
n_dup = zeros(1, numel(cracks));
for c = 1:numel(cracks)
    n_before = size(mod.nds, 1);
    % fn_2d_add_crack keeps the node at each crack end attached. An end on
    % the domain boundary (surface-breaking crack) must open, so the split
    % line is extended 2h beyond it, as in prepare_peng_geometry.m.
    split = cracks{c};
    d = (split(2, :) - split(1, :)) / norm(split(2, :) - split(1, :));
    ends_out = on_boundary(split, bounds);
    if ends_out(1), split(1, :) = split(1, :) - 2 * hm * d; end
    if ends_out(2), split(2, :) = split(2, :) + 2 * hm * d; end
    mod = fn_2d_add_crack(mod, el_types, split, [], 0);
    n_dup(c) = size(mod.nds, 1) - n_before;
    % Interior crack points are duplicated; points at free ends are not.
    expected = size(crack_pts{c}, 1) - 2 + sum(on_boundary(cracks{c}, bounds));
    assert(n_dup(c) == expected, 'Crack %d: %d duplicated nodes, expected %d.', c, n_dup(c), expected);
end
mod_cracked = mod;

% Every new free edge must lie on one of the requested crack segments,
% and together they must span each crack exactly.
old_edges = sort(freeBoundary(triangulation(base.els, base.nds)), 2);
new_edges = freeBoundary(triangulation(mod.els, mod.nds));
[found, map] = ismember(mod.nds, base.nds, 'rows');
assert(all(found), 'Cracked model has nodes not in the intact mesh.');
edges = sort(map(new_edges), 2);
cuts = edges(~ismember(edges, old_edges, 'rows'), :);
cut_nds = base.nds(unique(cuts(:)), :);
dist = inf(size(cut_nds, 1), 1);
for c = 1:numel(cracks)
    dist = min(dist, seg_dist(cut_nds, cracks{c}(1, :), cracks{c}(2, :)));
    end_dist = min(vecnorm(cut_nds - cracks{c}(1, :), 2, 2)) + min(vecnorm(cut_nds - cracks{c}(2, :), 2, 2));
    assert(end_dist < 1e-12, 'Crack %d faces do not reach both requested end points.', c);
end
assert(max(dist) < 1e-12, 'A crack face edge lies off the requested crack line.');

A = base.nds(base.els(:, 1), :); B = base.nds(base.els(:, 2), :); C = base.nds(base.els(:, 3), :);
area2 = abs((B(:, 1) - A(:, 1)) .* (C(:, 2) - A(:, 2)) - (B(:, 2) - A(:, 2)) .* (C(:, 1) - A(:, 1)));
longest = max([vecnorm(B - A, 2, 2), vecnorm(C - A, 2, 2), vecnorm(C - B, 2, 2)], [], 2);

info.hx = hx; info.hy = hy;
info.min_altitude = min(area2 ./ longest);
info.n_nodes_intact = size(base.nds, 1);
info.n_nodes_cracked = size(mod.nds, 1);
info.n_elements = size(base.els, 1);
info.crack_points = crack_pts;
info.duplicated_nodes = n_dup;
end

function tf = on_boundary(seg, bounds)
tol = 1e-12;
tf = abs(seg(:, 1) - bounds(1)) < tol | abs(seg(:, 1) - bounds(2)) < tol | ...
     abs(seg(:, 2) - bounds(3)) < tol | abs(seg(:, 2) - bounds(4)) < tol;
end

function d = seg_dist(pts, a, b)
L = norm(b - a); u = (b - a) / L;
s = max(0, min(L, (pts - a) * u'));
d = vecnorm(pts - (a + s * u), 2, 2);
end
