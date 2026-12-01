function [mod_defect, mod_intact, info] = undt_fe_mesh_2d_defects(bounds, h, defects, el_types, varargin)
%UNDT_FE_MESH_2D_DEFECTS Rectangular CPE3 mesh with straight cracks and voids on constrained boundaries.
%
%   [mod_defect, mod_intact, info] = undt_fe_mesh_2d_defects(bounds, h, defects, el_types)
%   [...] = undt_fe_mesh_2d_defects(..., 'exclusion_factor', 0.65)
%
%   bounds   - [x_min x_max y_min y_max] of the rectangular domain (m)
%   h        - target element size (m); grid spacing adjusted so nodes fall on all four edges
%   defects  - struct array (or cell array of structs) with fields
%                type : 'crack' or 'void'
%                pts  : crack - 2x2 [x1 y1; x2 y2] (one straight segment)
%                       void  - n x 2 closed polygon (first point NOT repeated), any orientation;
%                               it is resampled to equal arc-length spacing ~ h
%   el_types - BristolFE element type list (fn_2d_el_types())
%
%   Generalises undt_fe_mesh_2d_cracked (cracks only), which it reproduces exactly when every
%   defect is a crack. A regular grid of nodes is triangulated with every crack as a chain of
%   constrained edges and every void boundary as a closed constrained loop (grid points within
%   exclusion_factor*h of a defect are replaced by points on it), so the defect geometry is
%   represented exactly by element edges. The intact model is that triangulation (material
%   everywhere). The defect model is built from it with BristolFE's own routines:
%     voids  - fn_2d_add_inclusion_or_void(mod, el_types, polygon, 0, []): elements whose centre
%              is inside the polygon are deleted and unused nodes removed (node renumbering);
%     cracks - fn_2d_add_crack (traction-free faces, zero opening; duplicated face nodes appended).
%   Elements are identical outside the defects, so intact-model subtraction removes geometric
%   arrivals exactly.
%
%   info.node_map(i) is the defect-model index of intact node i (0 if the node was removed with
%   a void). For crack-only meshes it is the identity (nodes 1..n_intact are kept in place).
%   info also has grid spacings, smallest triangle altitude, node/element counts, the defect
%   points and the duplicated crack-face node counts.

p = inputParser;
p.addParameter('exclusion_factor', 0.65);
p.parse(varargin{:});
excl = p.Results.exclusion_factor;
if iscell(defects), defects = [defects{:}]; end

xmin = bounds(1); xmax = bounds(2); ymin = bounds(3); ymax = bounds(4);
nx = ceil((xmax - xmin) / h) + 1;
ny = ceil((ymax - ymin) / h) + 1;
xg = linspace(xmin, xmax, nx);
yg = linspace(ymin, ymax, ny);
hx = xg(2) - xg(1); hy = yg(2) - yg(1); hm = max(hx, hy);
[X, Y] = meshgrid(xg, yg);
pts = [X(:), Y(:)];

nd = numel(defects);
dpts = cell(1, nd);
for c = 1:nd
    q = defects(c).pts;
    switch defects(c).type
        case 'crack'
            a = q(1, :); b = q(2, :);
            L = norm(b - a); d = (b - a) / L;
            rel = pts - a;
            along = rel * d';
            across = abs(rel(:, 1) * d(2) - rel(:, 2) * d(1));
            pts(across < excl * hm & along > -hm & along < L + hm, :) = [];
            dpts{c} = a + linspace(0, 1, ceil(L / hm) + 1)' * (b - a);
        case 'void'
            loop = resample_loop(q, hm);
            pts(poly_dist(pts, loop) < excl * hm, :) = [];
            dpts{c} = loop;
        otherwise
            error('Unknown defect type %s.', defects(c).type);
    end
end

n0 = size(pts, 1);
constraints = zeros(0, 2);
all_def = zeros(0, 2);
for c = 1:nd
    k = size(dpts{c}, 1);
    idx = n0 + size(all_def, 1) + (1:k)';
    if strcmp(defects(c).type, 'crack')
        constraints = [constraints; idx(1:end-1), idx(2:end)]; %#ok<AGROW>
    else
        constraints = [constraints; idx, circshift(idx, -1)]; %#ok<AGROW>
    end
    all_def = [all_def; dpts{c}]; %#ok<AGROW>
end
pts = [pts; all_def];
tri = delaunayTriangulation(pts, constraints);
assert(size(tri.Points, 1) == size(pts, 1), 'Triangulation added or merged points; check defect geometry.');

base.nds = tri.Points;
base.els = tri.ConnectivityList;
base.el_mat_i = ones(size(base.els, 1), 1);
base.el_typ_i = base.el_mat_i * find(strcmp(el_types, 'CPE3'));
base.el_abs_i = zeros(size(base.els, 1), 1);
mod_intact = base;

% ---------------------------------------------------------------- voids (BristolFE)
mod = base;
n_removed = zeros(1, nd);
for c = find(strcmp({defects.type}, 'void'))
    n_before = size(mod.els, 1);
    mod = fn_2d_add_inclusion_or_void(mod, el_types, dpts{c}, 0, []);
    n_removed(c) = n_before - size(mod.els, 1);
    assert(n_removed(c) > 0, 'Void %d removed no elements (smaller than the mesh?).', c);
end
[kept, node_map] = ismember(base.nds, mod.nds, 'rows');
node_map(~kept) = 0;
assert(all(~kept == inside_any_void(base.nds, defects, dpts)), ...
    'Removed nodes are not exactly the nodes strictly inside the voids.');

% ---------------------------------------------------------------- cracks (BristolFE)
n_dup = zeros(1, nd);
for c = find(strcmp({defects.type}, 'crack'))
    n_before = size(mod.nds, 1);
    split = defects(c).pts;
    d = (split(2, :) - split(1, :)) / norm(split(2, :) - split(1, :));
    ends_out = on_boundary(split, bounds);
    if ends_out(1), split(1, :) = split(1, :) - 2 * hm * d; end
    if ends_out(2), split(2, :) = split(2, :) + 2 * hm * d; end
    mod = fn_2d_add_crack(mod, el_types, split, [], 0);
    n_dup(c) = size(mod.nds, 1) - n_before;
    expected = size(dpts{c}, 1) - 2 + sum(on_boundary(defects(c).pts, bounds));
    assert(n_dup(c) == expected, 'Crack %d: %d duplicated nodes, expected %d.', c, n_dup(c), expected);
end
mod_defect = mod;
if ~any(strcmp({defects.type}, 'void'))
    assert(isequal(node_map(:)', 1:size(base.nds, 1)), 'Crack-only mesh must keep intact node numbering.');
end

% Every new free edge must lie on a crack segment or a void boundary; each crack must span
% its end points.
old_edges = sort(freeBoundary(triangulation(base.els, base.nds)), 2);
new_edges = freeBoundary(triangulation(mod.els, mod.nds));
[found, map] = ismember(mod.nds, base.nds, 'rows');
assert(all(found), 'Defect model has nodes not in the intact mesh.');
edges = sort(map(new_edges), 2);
cuts = edges(~ismember(edges, old_edges, 'rows'), :);
mid = (base.nds(cuts(:, 1), :) + base.nds(cuts(:, 2), :)) / 2;
dist = inf(size(mid, 1), 1);
for c = 1:nd
    if strcmp(defects(c).type, 'crack')
        dist = min(dist, seg_dist(mid, defects(c).pts(1, :), defects(c).pts(2, :)));
        cn = base.nds(unique(cuts(:)), :);
        end_dist = min(vecnorm(cn - defects(c).pts(1, :), 2, 2)) + min(vecnorm(cn - defects(c).pts(2, :), 2, 2));
        assert(end_dist < 1e-12, 'Crack %d faces do not reach both requested end points.', c);
    else
        dist = min(dist, poly_dist(mid, dpts{c}));
    end
end
assert(isempty(dist) || max(dist) < 1e-12, 'A new free edge lies off every requested defect boundary.');

A = base.nds(base.els(:, 1), :); B = base.nds(base.els(:, 2), :); C = base.nds(base.els(:, 3), :);
area2 = abs((B(:, 1) - A(:, 1)) .* (C(:, 2) - A(:, 2)) - (B(:, 2) - A(:, 2)) .* (C(:, 1) - A(:, 1)));
longest = max([vecnorm(B - A, 2, 2), vecnorm(C - A, 2, 2), vecnorm(C - B, 2, 2)], [], 2);

info.hx = hx; info.hy = hy;
info.min_altitude = min(area2 ./ longest);
info.n_nodes_intact = size(base.nds, 1);
info.n_nodes_defect = size(mod.nds, 1);
info.n_nodes_cracked = info.n_nodes_defect;           % name used by undt_fe_mesh_2d_cracked
info.n_elements = size(base.els, 1);
info.n_elements_removed = n_removed;
info.defect_points = dpts;
info.crack_points = dpts(strcmp({defects.type}, 'crack'));
info.duplicated_nodes = n_dup;
info.node_map = node_map(:);
end

function loop = resample_loop(q, hm)
% Equal arc-length resampling of a closed polygon (first point not repeated), spacing <= hm.
qq = [q; q(1, :)];
seg = vecnorm(diff(qq), 2, 2);
s = [0; cumsum(seg)];
n = max(8, ceil(s(end) / hm));
t = (0:n - 1)' / n * s(end);
loop = [interp1(s, qq(:, 1), t), interp1(s, qq(:, 2), t)];
end

function d = poly_dist(pts, loop)
d = inf(size(pts, 1), 1);
k = size(loop, 1);
for i = 1:k
    d = min(d, seg_dist(pts, loop(i, :), loop(mod(i, k) + 1, :)));
end
end

function in = inside_any_void(nds, defects, dpts)
in = false(size(nds, 1), 1);
for c = find(strcmp({defects.type}, 'void'))
    [inp, onb] = inpolygon(nds(:, 1), nds(:, 2), dpts{c}(:, 1), dpts{c}(:, 2));
    in = in | (inp & ~onb & poly_dist(nds, dpts{c}) > 1e-12);
end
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
