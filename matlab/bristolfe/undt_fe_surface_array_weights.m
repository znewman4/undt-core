function [nodes, W] = undt_fe_surface_array_weights(nds, surface_y, centres_x, width, varargin)
%UNDT_FE_SURFACE_ARRAY_WEIGHTS Node sets and weights for a linear array on a flat FE surface.
%
%   [nodes, W] = undt_fe_surface_array_weights(nds, surface_y, centres_x, width)
%   [...] = undt_fe_surface_array_weights(..., 'tol', 1e-9)
%
%   nds       - n_nodes x 2 FE node coordinates (m)
%   surface_y - y coordinate of the (horizontal) surface carrying the array
%   centres_x - n_el vector of element-centre x coordinates (m)
%   width     - element width (m)
%
%   nodes - column vector of surface node indices used by any element
%   W     - n_el x numel(nodes) weights; each row sums to 1
%
%   Each surface node represents the strip halfway to its neighbours. Its
%   weight for an element is the overlap of that strip with the element face
%   [xc - w/2, xc + w/2], divided by w. Used as force weights this applies a
%   uniform traction of total force 1 over the face; used as displacement
%   weights it gives the face-averaged displacement. Using the same W for
%   both makes the simulated FMC reciprocal, and the effective element width
%   is exactly w regardless of how the mesh aligns with the element edges.

p = inputParser;
p.addParameter('tol', 1e-9);
p.parse(varargin{:});

on_surface = find(abs(nds(:, 2) - surface_y) < p.Results.tol);
[xs, order] = sort(nds(on_surface, 1));
on_surface = on_surface(order);
mid = (xs(1:end-1) + xs(2:end)) / 2;
lo = [xs(1); mid];
hi = [mid; xs(end)];

n_el = numel(centres_x);
Wfull = zeros(n_el, numel(on_surface));
for k = 1:n_el
    a = centres_x(k) - width / 2;
    b = centres_x(k) + width / 2;
    assert(a >= xs(1) && b <= xs(end), 'Element %d extends beyond the meshed surface.', k);
    Wfull(k, :) = max(0, min(hi, b) - max(lo, a))' / width;
end
assert(all(abs(sum(Wfull, 2) - 1) < 1e-9), 'Element weights do not sum to one.');
used = any(Wfull > 0, 1);
nodes = on_surface(used);
W = Wfull(:, used);
end
