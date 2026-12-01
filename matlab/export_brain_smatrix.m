function export_brain_smatrix(exp_mat, out_path, focal_xz, opts)
%EXPORT_BRAIN_SMATRIX  Run BRAIN's 2D S-matrix (original method) and save a parity reference.
%
%   export_brain_smatrix(exp_mat, out_path, focal_xz)
%   export_brain_smatrix(exp_mat, out_path, focal_xz, opts)
%
%   exp_mat   BRAIN exp_data .mat (e.g. data/steel_notch_initial_confirmation/above_view/experimental_fmc.mat)
%   out_path  output .mat (v7), e.g. .../above_view/brain_smatrix.mat
%   focal_xz  [x, z] focal point in m. Use the point BRAIN's GUI reports, or the Python
%             find_focal_point result printed by scripts/smatrix_real_vs_fe.py.
%   opts      optional struct; fields default to BRAIN's GUI defaults:
%             centre_freq 5e6, fract_bandwidth 1, aperture_els 8, el_width (from array or 0.53e-3),
%             correct_for_el_directivity 1, correct_for_propagation_dist 1.
%
%   Needs brain1 on the path. fn_2d_s_matrix_orig_method is a local function of
%   Analysis/fn_2d_smatrix_orig_method_wrapper.m, so it is extracted verbatim from YOUR BRAIN
%   install into a temp folder at run time (nothing from BRAIN is copied into this repo).
%   Saves s_m_re, s_m_im, s_phi, focal_xz, filter, the options used and the brain1 path.
if nargin < 4, opts = struct(); end
load(exp_mat, 'exp_data');

def.centre_freq = 5e6;
def.fract_bandwidth = 1;
def.aperture_els = 8;
if isfield(exp_data.array, 'el_x2')
    def.el_width = abs(max([exp_data.array.el_x2(1) - exp_data.array.el_xc(1), ...
        exp_data.array.el_x1(1) - exp_data.array.el_xc(1)])) * 2;
else
    def.el_width = 0.53e-3;
end
def.correct_for_el_directivity = 1;
def.correct_for_propagation_dist = 1;
def.speed_ratio = 2;                       % passed by BRAIN's GUI, unused by the method
f = fieldnames(def);
for k = 1:numel(f)
    if ~isfield(opts, f{k}), opts.(f{k}) = def.(f{k}); end
end
opts.x = focal_xz(1);
opts.z = focal_xz(2);

wrapper = which('fn_2d_smatrix_orig_method_wrapper');
if isempty(wrapper), error('brain1 is not on the MATLAB path'); end
src = fileread(wrapper);
i0 = strfind(src, 'function s = fn_2d_s_matrix_orig_method');
i1 = strfind(src, 'function crack_length = fn_crack_length_from_hwhm');
if isempty(i0) || isempty(i1), error('could not locate fn_2d_s_matrix_orig_method in %s', wrapper); end
tmp = tempname; mkdir(tmp);
fid = fopen(fullfile(tmp, 'fn_2d_s_matrix_orig_method.m'), 'w');
fwrite(fid, src(i0(1):i1(1) - 1));
fclose(fid);
addpath(tmp);
cleanup = onCleanup(@() rmpath(tmp));

s = fn_2d_s_matrix_orig_method(exp_data, opts);

out.s_m_re = real(s.m);
out.s_m_im = imag(s.m);
out.s_phi = s.phi(:)';
out.focal_xz = [opts.x, opts.z];
out.filter = fn_calc_filter(exp_data.time, opts.centre_freq, opts.centre_freq * opts.fract_bandwidth / 2);
out.centre_freq = opts.centre_freq;
out.fract_bandwidth = opts.fract_bandwidth;
out.aperture_els = opts.aperture_els;
out.el_width = opts.el_width;
out.correct_for_el_directivity = opts.correct_for_el_directivity;
out.correct_for_propagation_dist = opts.correct_for_propagation_dist;
out.brain_wrapper = wrapper;
save(out_path, '-struct', 'out', '-v7');
fprintf('saved %s: S %dx%d, isreal=%d\n', out_path, size(s.m, 1), size(s.m, 2), isreal(s.m));
end
