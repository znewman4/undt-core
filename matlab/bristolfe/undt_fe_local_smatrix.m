function out = undt_fe_local_smatrix(spec)
%UNDT_FE_LOCAL_SMATRIX Local FE S-matrix runs for an arbitrary 2D defect (cracks and/or voids).
%
%   out = undt_fe_local_smatrix(spec)
%
%   Builds the local model of docs/fe_smatrix360.md ("Local model for arbitrary defects") and
%   runs one incident mode on the full circle, resumably. Writes spec.out_dir/setup.mat (mesh
%   summary, recorded DoFs, monitor commutators, point-force test) and ang_###.mat per incident
%   angle, read by undt_core.scattering.fe_smatrix360 (Python). Returns out_dir.
%
%   spec fields (SI units; (x, z) with z = depth, the FE model uses (x, y), y = -z):
%     defects      struct array: type 'crack' (pts_xz 2x2) or 'void' (pts_xz n x 2 closed polygon),
%                  in the defect's own frame, centred on the origin (the S-matrix reference point)
%     material     name, c_l, c_s, rho
%     h            element size
%     frequency    centre frequency of the incident toneburst
%     local        loading_radius, monitor_radii (1 x n), clear_half_width, absorbing_thickness,
%                  exclusion_factor, safety_factor, end_time, output_dt, steps_per_call,
%                  incident_n_cycles
%     solver       mode, precision, use_gpu
%     angles_deg   incident propagation angles (from +z towards +x), e.g. 0:2:358
%     mode         'L' or 'T'
%     out_dir      output directory
%     tag          text appended to the run signature (e.g. config hash, entry id)
%
%   Checks (errors): every defect point lies inside loading_radius - 2h; loading and monitor
%   DoFs are more than 2h from every defect boundary and clear of damped elements; monitor
%   rings lie inside the clear region; forcing DoFs exist in both models.

L = spec.local;
h = spec.h;
mode = spec.mode;
assert(any(strcmp(mode, {'L', 'T'})), 'mode must be ''L'' or ''T''.');
if strcmp(mode, 'L'), c_inc = spec.material.c_l; else, c_inc = spec.material.c_s; end
out = spec.out_dir;
if ~exist(out, 'dir'), mkdir(out); end
diary(fullfile(out, 'run.log')); c = onCleanup(@() diary('off'));

% ---------------------------------------------------------------- mesh and materials
defs = spec.defects;
if iscell(defs), defs = [defs{:}]; end
fe_defs = struct('type', {}, 'pts', {});
all_pts = zeros(0, 2);
for k = 1:numel(defs)
    q = reshape(defs(k).pts_xz, [], 2);
    fe_defs(k).type = defs(k).type;
    fe_defs(k).pts = [q(:, 1), -q(:, 2)];
    all_pts = [all_pts; fe_defs(k).pts]; %#ok<AGROW>
end
assert(max(vecnorm(all_pts, 2, 2)) < L.loading_radius - 2 * h, 'Defect extends beyond loading_radius - 2h.');

b = L.clear_half_width + L.absorbing_thickness;
bounds = [-b, b, -b, b];
el_types = fn_2d_el_types();
matls = {fn_matl_isotropic_solid_defined_by_velocities(spec.material.name, ...
    spec.material.c_l, spec.material.c_s, spec.material.rho)};
[md, mi, info] = undt_fe_mesh_2d_defects(bounds, h, fe_defs, el_types, 'exclusion_factor', L.exclusion_factor);
inner = L.clear_half_width * [-1 -1; 1 -1; 1 1; -1 1];
md = fn_2d_add_absorbing_layer(md, inner, L.absorbing_thickness);
mi = fn_2d_add_absorbing_layer(mi, inner, L.absorbing_thickness);
mods = struct('cracked', md, 'intact', mi, 'node_map', info.node_map);

f = spec.frequency;
fe_options = struct('solver', 'BristolFE', 'solver_mode', spec.solver.mode, ...
    'solver_precision', spec.solver.precision, 'use_gpu_if_available', spec.solver.use_gpu, ...
    'dof_to_use', [1 2], 'field_output_every_n_frames', inf);
[fe_options.max_damping, fe_options.damping_power_law, fe_options.max_stiffness_reduction] = ...
    fn_optimum_absorbing_bdry_properties(L.absorbing_thickness, matls, f);
dt = info.min_altitude / spec.material.c_l / L.safety_factor;
time = 0:dt:L.end_time;
decim = max(1, round(L.output_dt / dt));

% ---------------------------------------------------------------- commutators
o = fe_options; o.return_matrices_only = 1;
mats = fn_FE_entry_point(mi, matls, el_types, [], o);
r = vecnorm(mi.nds, 2, 2);
inj = undt_fe_commutator(mats.K, mats.gl_lookup, r < L.loading_radius);
mon = cell(1, numel(L.monitor_radii));
rec_key = zeros(0, 2);
for k = 1:numel(L.monitor_radii)
    mon{k} = undt_fe_commutator(mats.K, mats.gl_lookup, r < L.monitor_radii(k));
    rec_key = [rec_key; mon{k}.nd, mon{k}.df]; %#ok<AGROW>
end
[~, origin] = min(r);
rec_key = unique([rec_key; origin, 1; origin, 2], 'rows', 'stable');
rec.nd = rec_key(:, 1); rec.df = rec_key(:, 2);

ring_nd = [inj.nd; rec.nd(rec.nd ~= origin)];
d_def = inf(numel(ring_nd), 1);
for k = 1:numel(fe_defs)
    d_def = min(d_def, boundary_dist(mi.nds(ring_nd, :), fe_defs(k)));
end
assert(min(d_def) > 2 * h, 'Loading/monitor DoFs are within 2h of a defect.');
damped = unique(mi.els(mi.el_abs_i > 0, :));
assert(~any(ismember(ring_nd, damped)), 'Loading/monitor DoFs touch absorbing elements.');
assert(max(r(rec.nd)) < L.clear_half_width, 'Monitor ring outside the clear region.');
rec_present = info.node_map(rec.nd) > 0;
assert(all(rec_present | rec.nd == origin), 'A monitor DoF is missing from the defect model.');

fprintf(['Local S-matrix model: h = %.3f mm, %d nodes (defect model %d), %d elements, dt = %.3f ns, %d steps,\n' ...
    '  decimation %d; %d forcing DoFs, %d recorded DoFs; %d defect(s); origin node at %.2g mm.\n'], h * 1e3, ...
    info.n_nodes_intact, info.n_nodes_defect, info.n_elements, dt * 1e9, numel(time), decim, numel(inj.gi), ...
    numel(rec.nd), numel(fe_defs), r(origin) * 1e3);

wave.f = f;
wave.n_cycles = L.incident_n_cycles;
wave.t_c = (L.loading_radius + 4 * h) / c_inc + wave.n_cycles / (2 * f);
geom = sprintf('%.9g,', all_pts');
signature = sprintf(['local-smatrix|h=%.6g|dt=%.6g|nt=%d|b=%.9g|defects=%s|types=%s|cl=%g|cs=%g|rho=%g|' ...
    'f=%g|nc=%d|Rl=%.9g|Rm=%s|tc=%.9g|dec=%d|mode=%s|n_ang=%d|ang0=%g|dang=%g|tag=%s'], h, dt, numel(time), b, ...
    geom, strjoin({fe_defs.type}, ','), spec.material.c_l, spec.material.c_s, spec.material.rho, f, ...
    wave.n_cycles, L.loading_radius, sprintf('%.9g,', L.monitor_radii), wave.t_c, decim, mode, ...
    numel(spec.angles_deg), spec.angles_deg(1), spec.angles_deg(min(2, end)) - spec.angles_deg(1), spec.tag);

% ---------------------------------------------------------------- setup + point-force test
setup_file = fullfile(out, 'setup.mat');
if ~exist(setup_file, 'file')
    T = wave.n_cycles / f;
    g = @(tau) 0.5 * (1 + cos(2 * pi * tau / T)) .* sin(2 * pi * f * tau) .* (abs(tau) <= T / 2);
    frc = g(time - wave.t_c);
    steps = cell(1, 2);
    for s = 1:2
        steps{s}.load.time = time; steps{s}.load.frcs = frc;
        steps{s}.load.frc_nds = origin; steps{s}.load.frc_dfs = s;
        steps{s}.load.frc_wts = (s == 1) - (s == 2);           % +x, then +z = -y
        steps{s}.mon.dsp_nds = rec.nd; steps{s}.mon.dsp_dfs = rec.df;
    end
    res = fn_FE_entry_point(mi, matls, el_types, steps, fe_options);
    keep_t = 1:decim:numel(time);
    S = struct();
    S.point_force_x = single(gather(res{1}.dsps(:, keep_t)));
    S.point_force_z = single(gather(res{2}.dsps(:, keep_t)));
    S.point_force_signal = frc;
    S.time = time; S.dt = dt; S.decim = decim; S.time_dec = time(keep_t); S.h = h;
    S.rec_nd = rec.nd; S.rec_df = rec.df; S.rec_xy = mi.nds(rec.nd, :); S.origin_node = origin;
    S.origin_xy = mi.nds(origin, :); S.rec_present_in_defect_model = double(rec_present);
    S.monitor_radii = L.monitor_radii; S.loading_radius = L.loading_radius;
    for k = 1:numel(mon)
        [~, ri] = ismember([mon{k}.nd, mon{k}.df], rec_key, 'rows');
        [I, J, V] = find(mon{k}.C);
        S.(sprintf('mon%d_I', k)) = ri(I); S.(sprintf('mon%d_J', k)) = ri(J); S.(sprintf('mon%d_V', k)) = V;
    end
    S.n_forcing_dofs = numel(inj.gi); S.wave_t_c = wave.t_c; S.wave_n_cycles = wave.n_cycles; S.f = f;
    S.n_nodes = info.n_nodes_intact; S.n_nodes_cracked = info.n_nodes_defect; S.n_elements = info.n_elements;
    S.n_elements_removed = sum(info.n_elements_removed);
    S.min_altitude = info.min_altitude; S.duplicated_nodes = info.duplicated_nodes;
    S.defect_points_xy = cell2mat(info.defect_points(:)); S.signature = signature; S.angles_deg = spec.angles_deg;
    S.incident_mode = mode; S.c_incident = c_inc; S.c_l = spec.material.c_l; S.c_s = spec.material.c_s;
    S.rho = spec.material.rho;
    save(setup_file, '-struct', 'S', '-v7.3');
    fprintf('Saved %s\n', setup_file);
    clear res S
else
    s = load(setup_file, 'signature');
    assert(strcmp(s.signature, signature), 'setup.mat was made with different settings.');
end

undt_fe_run_plane_wave_scattering(mods, matls, el_types, fe_options, time, inj, rec, ...
    spec.angles_deg, c_inc, wave, decim, L.steps_per_call, out, signature, mode);
end

function d = boundary_dist(pts, def)
q = def.pts;
if strcmp(def.type, 'crack')
    d = seg_dist(pts, q(1, :), q(2, :));
else
    d = inf(size(pts, 1), 1);
    k = size(q, 1);
    for i = 1:k
        d = min(d, seg_dist(pts, q(i, :), q(mod(i, k) + 1, :)));
    end
end
end

function d = seg_dist(pts, a, b)
L = norm(b - a); u = (b - a) / L;
s = max(0, min(L, (pts - a) * u'));
d = vecnorm(pts - (a + s * u), 2, 2);
end
