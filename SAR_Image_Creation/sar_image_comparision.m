clc; clear all; close all;


%% ---- Load Data ----
input_file = '2TX-1Reflector-Untapered-Discrete';
d = load(input_file);

%% ---- Create Output Folder ----
out_dir = fullfile(pwd, input_file);
if ~exist(out_dir, 'dir'), mkdir(out_dir); end

%% ---- Extract Raw Data (keep TX channels separate) ----
if ndims(d.data) == 5
    raw1 = squeeze(d.data(:,1,:,1,1));   % TX1 [Np x Nr]
    raw2 = squeeze(d.data(:,2,:,1,1));   % TX2 [Np x Nr]
else
    raw1 = squeeze(d.data(:,:,1,1));
    raw2 = squeeze(d.data(:,:,1,2));
end

[Np, Nr] = size(raw1);


%% ---- SVD Denoising (per TX) ----
k = 9;
[U1,S1,V1] = svd(raw1, 'econ');  raw1 = U1(:,1:k)*S1(1:k,1:k)*V1(:,1:k)';
[U2,S2,V2] = svd(raw2, 'econ');  raw2 = U2(:,1:k)*S2(1:k,1:k)*V2(:,1:k)';

%% ---- Parameters ----
c           = physconst('LightSpeed');
fc          = 10.5e9;
lambda      = c / fc;
fs          = 25e6;
bw          = 500e6;
dx          = 1 / (Np - 1);
dr          = c / (2*bw);
R_true      = 10.0;
ramp_time_s = 300e-6;
signal_freq = 100e3;
slope       = bw / ramp_time_s;
dB_range    = 40;
range_lim   = [0 15];

%% ---- Axes ----
global sort_idx
fft_freqs  = fftFreq(Nr, 1/fs);
range_axis = (fft_freqs - signal_freq) * c / (2*slope) - 1.5;
[rngplot, sort_idx] = sort(range_axis);

x_ap           = (0:Np-1) * dx;
total_aperture = (Np-1) * dx;
crossRangeRes  = lambda * R_true / (2 * total_aperture);
fprintf('Aperture: %.3f m | Cross-range resolution: %.4f m\n', total_aperture, crossRangeRes);

%% ---- DC Removal (per TX) ----
raw1_dc = raw1 - mean(raw1, 1);
raw2_dc = raw2 - mean(raw2, 1);
raw_combined = raw1+raw2;
raw_combined_dc_removal = raw_combined -mean(raw_combined,1);
%% ---- Windowing & Range Compression (per TX) ----
win_range = blackmanharris(Nr).';
rc1 = fft(raw1_dc .* win_range, [], 2);    % [Np x Nr]
rc2 = fft(raw2_dc .* win_range, [], 2);    % [Np x Nr]
rc_combined = fft(raw_combined_dc_removal .* win_range, [], 2);    % [Np x Nr]

%% ---- Phase Correction: TX1 ----
% The search bounds of 36 - 76 ensures we ignore the antenna spillover 
[bin1, xr1] = Search_Matrix(rc1.', 36, 76);
x_target1   = x_ap(xr1);
R_geom1     = sqrt((x_ap - x_target1).^2 + range_axis(bin1).^2);
phi_geom1   = -4*pi*fc/c * R_geom1;
phi_meas1   = angle(rc1(:, bin1)).';
phi_err1    = phi_meas1 - phi_geom1;
rc1_corr    = rc1 .* exp(-1j * phi_err1.');

%% ---- Phase Correction: TX2 ----

[bin2, xr2] = Search_Matrix(rc2.', 36, 76);
x_target2   = x_ap(xr2);
R_geom2     = sqrt((x_ap - x_target2).^2 + range_axis(bin2).^2);
phi_geom2   = -4*pi*fc/c * R_geom2;
phi_meas2   = angle(rc2(:, bin2)).';
phi_err2    = phi_meas2 - phi_geom2;
rc2_corr    = rc2 .* exp(-1j * phi_err2.');

[bin3, xr3] = Search_Matrix(rc_combined.', 36, 76);
x_target3   = x_ap(xr3);
R_geom3     = sqrt((x_ap - x_target3).^2 + range_axis(bin3).^2);
phi_geom3   = -4*pi*fc/c * R_geom3;
phi_meas3   = angle(rc_combined(:, bin3)).';
phi_err3   = phi_meas3 - phi_geom3;
rc_combined_corr    = rc_combined.* exp(-1j * phi_err3.');

%% ---- Combine After Independent Processing ----
rc_combined = rc1_corr + rc2_corr;           % coherent sum after phase correction
rc_diff     = rc_combined_corr;        % your weighted difference

%% ---- Images ----
% Individual TX images (DC removed only, no phase correction)
img_tx1_dc = Fourier_SAR(raw1_dc, []);
img_tx2_dc = Fourier_SAR(raw2_dc, []);

% Individual TX images (phase corrected)
img_tx1_pc = posFFT_image(rc1_corr, sort_idx);
img_tx2_pc = posFFT_image(rc2_corr, sort_idx);

% Combined images
img_combined_pc = posFFT_image(rc_combined, sort_idx);
img_diff_pc     = posFFT_image(rc_diff, sort_idx);


% ---- Display & Save ----
dx = 15e-3;
cr_axis = (-Np/2 : Np/2-1) * lambda / (2 * Np * dx);

fig1 = figure('Position', [100 100 600 1200]);
subplot(2,1,1);
show_sar(cr_axis, rngplot, img_tx1_dc, 'SAR image after DC removal & windowing on Rx1', range_lim, dB_range);
subplot(2,1,2);
show_sar(cr_axis, rngplot, img_tx2_dc, 'SAR image after DC removal & windowing on Rx2', range_lim, dB_range);
saveas(fig1, fullfile(out_dir, 'DC_Removal.png'));

fig2 = figure('Position', [100 100 600 1200]);
subplot(2,1,1);
show_sar(cr_axis, rngplot, img_tx1_pc, 'SAR image after DC removal + windowing on Rx2 + phase correction on Rx1 ', range_lim, dB_range);
subplot(2,1,2);
show_sar(cr_axis, rngplot, img_tx2_pc, 'SAR image after DC removal + windowing on Rx2 + phase correction on Rx2 ', range_lim, dB_range);
saveas(fig2, fullfile(out_dir, 'Phase_Corrected.png'))
fig3 = figure('Position', [100 100 600 1200]);
subplot(2,1,1);
show_sar(cr_axis, rngplot, img_combined_pc, 'Coherent sum of SAR Images', range_lim, dB_range);
subplot(2,1,2);
show_sar(cr_axis, rngplot, img_diff_pc, ...
    {'SAR image formation after DC removal + windowing +', ...
     'phase correction on the sum of Rx1, Rx2, Rx3, and Rx4'}, ...
    range_lim, dB_range);saveas(fig3, fullfile(out_dir, 'Combined.png'));


%% ========== Local Functions ==========

function freqs = fftFreq(n, d)
    freqs = (0:n-1).' / (n * d);
    freqs(freqs >= 1/(2*d)) = freqs(freqs >= 1/(2*d)) - 1/d;
end

function img_sorted = Fourier_SAR(data, ~)
    global sort_idx
    [Np_d, Nr_d] = size(data);
    win_az  = blackmanharris(Np_d);
    win_rng = blackmanharris(Nr_d).';
    data_w  = (win_az .* data) .* win_rng;
    rng_fft = fft(data_w, [], 2);
    img_2d  = fftshift(fft(rng_fft, [], 1), 1);
    img_sorted = 20*log10(abs(img_2d)).';
    img_sorted = img_sorted(sort_idx, :);
end

function img_sorted = posFFT_image(rc_corr, sort_idx)
    cdata   = rc_corr.';
    win_az  = blackmanharris(size(cdata,2)).';
    pos_FFT = fftshift(fft(cdata .* win_az, [], 2), 2);
    img     = 20*log10(abs(pos_FFT));
    img_sorted = img(sort_idx, :);
end


function show_sar(x_ap, rngplot, img, ttl, range_lim, dB_range)
    peak = max(img(:));
    imagesc(x_ap, rngplot, img);
    clim([peak - dB_range, peak]);
    axis xy; colorbar;
    title(ttl, 'FontSize', 9);
    xlabel('Cross-Range (m)', 'FontSize', 9);
    ylabel('Range (m)', 'FontSize', 9);
    set(gca, 'FontSize', 8);
    ylim(range_lim);
    xlim([x_ap(1) x_ap(end)]);
    % ---- Cart annotation ----
    rectangle('Position', [-0.1, 8, .20, 4], ...
              'EdgeColor', 'r', 'LineWidth', 1.5, 'LineStyle', '--');
    text(0.150, 10, 'Cart', 'Color', 'r', 'FontSize', 10, 'FontWeight', 'bold');

end


function [row, col] = Search_Matrix(data, min_row, max_row)
    mask = NaN(size(data));
    mask(min_row:max_row, :) = data(min_row:max_row, :);
    [~, idx]   = max(mask, [], 'all');
    [row, col] = ind2sub(size(mask), idx);
end
