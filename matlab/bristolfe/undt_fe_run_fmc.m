function undt_fe_run_fmc(mod, matls, el_types, fe_options, time, pulse, nodes, W, dof, normal_sign, tx_list, chunk, out_dir, signature)
%UNDT_FE_RUN_FMC Run BristolFE once per transmitter, saving all-receiver A-scans to disk.
%
%   undt_fe_run_fmc(mod, matls, el_types, fe_options, time, pulse, nodes, W, ...
%                   dof, normal_sign, tx_list, chunk, out_dir, signature)
%
%   nodes, W     - array node set and n_el x numel(nodes) weights
%                  (undt_fe_surface_array_weights)
%   dof          - BristolFE DoF for loading and reception (2 = y in 2D)
%   normal_sign  - +1 or -1 so that force and displacement are positive in
%                  the chosen normal direction
%   tx_list      - 1-based transmitter indices to run
%   chunk        - transmitters per fn_FE_entry_point call (matrices are
%                  built once per call)
%   out_dir      - one file per transmitter, tx_###.mat with a 0-based
%                  index in the name; fields dsps (n_el x n_t single,
%                  receivers in element order), tx (0-based), time, signature
%   signature    - char describing the model/settings. Existing files with
%                  the same signature are skipped (resume); a different
%                  signature is an error, so stale results are never mixed.

if ~exist(out_dir, 'dir'), mkdir(out_dir); end
todo = [];
for tx = tx_list(:)'
    f = tx_file(out_dir, tx);
    if exist(f, 'file')
        s = load(f, 'signature');
        assert(strcmp(s.signature, signature), ...
            'Existing %s was made with different settings; move it aside first.', f);
    else
        todo(end + 1) = tx; %#ok<AGROW>
    end
end
fprintf('%s: %d of %d transmitters to run.\n', out_dir, numel(todo), numel(tx_list));

for start = 1:chunk:numel(todo)
    batch = todo(start:min(start + chunk - 1, numel(todo)));
    steps = cell(1, numel(batch));
    for s = 1:numel(batch)
        w = W(batch(s), :);
        use = w > 0;
        steps{s}.load.time = time;
        steps{s}.load.frcs = pulse;
        steps{s}.load.frc_nds = nodes(use);
        steps{s}.load.frc_dfs = dof * ones(nnz(use), 1);
        steps{s}.load.frc_wts = normal_sign * w(use)';
        steps{s}.mon.dsp_nds = nodes;
        steps{s}.mon.dsp_dfs = dof * ones(numel(nodes), 1);
        steps{s}.mon.dsp_wts = normal_sign * W;
    end
    t0 = tic;
    res = fn_FE_entry_point(mod, matls, el_types, steps, fe_options);
    for s = 1:numel(batch)
        dsps = single(res{s}.dsps);
        assert(all(isfinite(dsps(:))), 'Non-finite result for transmitter %d (unstable?).', batch(s));
        tx = batch(s) - 1; %#ok<NASGU>
        save(tx_file(out_dir, batch(s)), 'dsps', 'tx', 'time', 'signature', '-v7');
    end
    fprintf('  transmitters %d-%d done in %.1f s\n', batch(1) - 1, batch(end) - 1, toc(t0));
end
end

function f = tx_file(out_dir, tx_1based)
f = fullfile(out_dir, sprintf('tx_%03d.mat', tx_1based - 1));
end
