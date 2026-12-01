function undt_fe_run_plane_wave_scattering(mods, matls, el_types, fe_options, time, inj, rec, angles_deg, ...
    c, wave, decim, chunk, out_dir, signature, mode)
%UNDT_FE_RUN_PLANE_WAVE_SCATTERING Local FE scattering runs for incident L or T plane waves (resumable).
%
%   undt_fe_run_plane_wave_scattering(mods, matls, el_types, fe_options, time, inj, rec, ...
%       angles_deg, c, wave, decim, chunk, out_dir, signature)          % L incidence
%   undt_fe_run_plane_wave_scattering(..., signature, mode)              % mode 'L' or 'T'
%
%   mods       - struct with fields cracked (the defect model) and intact, and optionally
%                node_map: node_map(i) = defect-model index of intact node i, 0 if absent
%                (undt_fe_mesh_2d_defects info.node_map; needed when a void renumbers nodes).
%                Without node_map the intact model's nodes must be nodes 1..n of the defect
%                model (undt_fe_mesh_2d_cracked guarantees this). inj and rec use intact
%                numbering; forcing nodes must exist in both models, and recorded nodes absent
%                from the defect model (inside a void) are returned as zeros there.
%   inj        - undt_fe_commutator of the intact model for the loading mask
%   rec        - struct with fields nd, df: DoFs to record (e.g. monitor-ring supports)
%   angles_deg - incident directions: propagation direction (sin t, cos t) in (x, z) with
%                z = -y (depth), i.e. the angle from +z (downwards) towards +x
%   c          - speed of the incident mode used for the analytical incident field
%                (c_L for 'L', c_S for 'T')
%   wave       - struct: t_c (time the envelope centre passes the origin), f, n_cycles.
%                Incident displacement p * g(t - t_c - d.x / c), with polarisation
%                p = d for 'L' and p = t = (-d_z, d_x) for 'T' ((x, z) components; t is d
%                rotated by +90 deg in the angle sense from +x towards +z, the convention of
%                undt_core.scattering.fe_farfield.transverse_dirs), and
%                g(tau) = Hann(tau) * sin(2 pi f tau) for |tau| <= n_cycles / (2 f)
%   decim      - keep every decim-th time sample of the records
%   chunk      - angles per fn_FE_entry_point call
%   out_dir    - one file per angle, ang_###.mat (0-based index): theta_deg, cracked,
%                intact (n_rec x nt_dec single, FE DoF values), signature
%   signature  - char; existing files with a different signature are an error
%   mode       - 'L' (default) or 'T'
%
%   BristolFE's explicit scheme applies the force sampled at step n to the equation at
%   step n-1, so the forcing at step n is C * U(t_{n-1}); the response then equals the
%   analytical incident field at the recorded times.

if nargin < 15 || isempty(mode), mode = 'L'; end
assert(any(strcmp(mode, {'L', 'T'})), 'mode must be ''L'' or ''T''.');
if ~exist(out_dir, 'dir'), mkdir(out_dir); end
todo = [];
for a = 1:numel(angles_deg)
    f = ang_file(out_dir, a);
    if exist(f, 'file')
        s = load(f, 'signature');
        assert(strcmp(s.signature, signature), 'Existing %s was made with different settings.', f);
    else
        todo(end + 1) = a; %#ok<AGROW>
    end
end
fprintf('%s: %d of %d incident angles to run.\n', out_dir, numel(todo), numel(angles_deg));

has_map = isfield(mods, 'node_map') && ~isempty(mods.node_map);
if has_map
    assert(all(mods.node_map(inj.nd) > 0), 'Forcing nodes are missing from the defect model.');
    assert(max(abs(mods.cracked.nds(mods.node_map(inj.nd), :) - mods.intact.nds(inj.nd, :)), [], 'all') < 1e-12, ...
        'node_map does not match node coordinates.');
end
dt = time(2) - time(1);
xy = mods.intact.nds(inj.nd, :);
T = wave.n_cycles / wave.f;
g = @(tau) 0.5 * (1 + cos(2 * pi * tau / T)) .* sin(2 * pi * wave.f * tau) .* (abs(tau) <= T / 2);
keep_t = 1:decim:numel(time);

for start = 1:chunk:numel(todo)
    batch = todo(start:min(start + chunk - 1, numel(todo)));
    steps = cell(1, numel(batch));
    for s = 1:numel(batch)
        th = angles_deg(batch(s)) * pi / 180;
        d_fe = [sin(th), -cos(th)];                       % propagation direction, FE (x, y)
        if strcmp(mode, 'L')
            p_fe = d_fe;
        else
            p_fe = [-cos(th), -sin(th)];                  % t = (-d_z, d_x) in (x, z) -> FE (x, -z)
        end
        comp = p_fe(inj.df)';
        delay = (xy * d_fe') / c;                         % d.x / c
        U = comp .* g((time - dt) - wave.t_c - delay);    % n_support x nt
        steps{s}.load.time = time;
        steps{s}.load.frc_nds = inj.nd;
        steps{s}.load.frc_dfs = inj.df;
        steps{s}.load.frcs = single(inj.C * U);
        steps{s}.mon.dsp_nds = rec.nd;
        steps{s}.mon.dsp_dfs = rec.df;
    end
    t0 = tic;
    out = struct();
    for name = ["cracked", "intact"]
        steps_m = steps;
        present = true(numel(rec.nd), 1);
        if name == "cracked" && has_map
            present = mods.node_map(rec.nd) > 0;
            for s = 1:numel(batch)
                steps_m{s}.load.frc_nds = mods.node_map(inj.nd);
                steps_m{s}.mon.dsp_nds = mods.node_map(rec.nd(present));
                steps_m{s}.mon.dsp_dfs = rec.df(present);
            end
        end
        res = fn_FE_entry_point(mods.(name), matls, el_types, steps_m, fe_options);
        for s = 1:numel(batch)
            r = gather(res{s}.dsps);
            assert(all(isfinite(r(:))), 'Non-finite result (unstable?).');
            assert(size(r, 1) == nnz(present), 'Some recorded DoFs are not in the model.');
            full = zeros(numel(rec.nd), numel(keep_t), 'single');
            full(present, :) = single(r(:, keep_t));
            out(s).(name) = full;
        end
    end
    for s = 1:numel(batch)
        theta_deg = angles_deg(batch(s)); %#ok<NASGU>
        cracked = out(s).cracked; intact = out(s).intact; %#ok<NASGU>
        incident_mode = mode; %#ok<NASGU>
        save(ang_file(out_dir, batch(s)), 'theta_deg', 'cracked', 'intact', 'signature', 'incident_mode', '-v7');
    end
    fprintf('  angles %g to %g deg done in %.1f s\n', angles_deg(batch(1)), angles_deg(batch(end)), toc(t0));
end
end

function f = ang_file(out_dir, a)
f = fullfile(out_dir, sprintf('ang_%03d.mat', a - 1));
end
