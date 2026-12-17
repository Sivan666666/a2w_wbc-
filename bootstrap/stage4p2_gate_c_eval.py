#!/usr/bin/env python3
"""Pure-CPU Stage 2 Gate C Forensic Comparator for a2wz1-stage4p2-parked-arm-buzz-polish-20261217.

Quantifies:
1. force60n 2-13s parked & light-load 6.0 Hz buzz forensics across:
   - P0_2_5s (2.0..5.0s, parked zero-force high-Z z=0.80m)
   - P1_X_6_9s (6.0..9.0s, parked +10N X light load)
   - P1_Y_10_13s (10.0..13.0s, parked +10N Y light load)
   - combined_2_13s (2.0..13.0s overall)
   Metrics: FzRL_hf (4-8Hz RMS & std), wtgt_hf (4-8Hz RMS mean & FL), wy_hf & wx_hf (4-8Hz pk & RMS),
   EE_pos_hf (4-8Hz RMS of 3D EE pos & Z in mm), z_flips_per_s (sign-flip rate of d(ee_z)/dt), EE err & est_f.
2. Gripper constant-closed verification across 0-60s & 45-60s (max |gripper_target|, max |gripper_q|).
3. Zero-regression audit across simdemo60 (including P5 26-30s chatter), ws60, and record48.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))

from bootstrap.isaaclab_bringup_common import write_json
from bootstrap.stage4_gate_a_eval import analyze_trace as analyze_base_trace
from bootstrap.stage4p1_gate_b_eval import _fft_4_8_peak_and_rms, analyze_simdemo60_p5_chatter

FORCE60N_BUZZ_WINDOWS = [
    ('P0_2_5s',        2.0,  5.0),
    ('P1_X_6_9s',      6.0,  9.0),
    ('P1_Y_10_13s',   10.0, 13.0),
    ('combined_2_13s', 2.0, 13.0),
]


def _sign_flips_per_s(sig, dt=0.02):
    x = np.asarray(sig, dtype=np.float64)
    if len(x) < 4:
        return 0.0
    dx = np.diff(x)
    # Ignore exact zeros by carrying non-zero signs
    nz = dx[np.abs(dx) > 1e-9]
    if len(nz) < 2:
        return 0.0
    flips = int(((nz[:-1] * nz[1:]) < 0.0).sum())
    dur_s = (len(x) - 1) * dt
    return round(flips / max(dur_s, 1e-6), 3)


def analyze_force60n_parked_buzz(run_dir: Path):
    z = np.load(run_dir / 'trace.npz')
    t = z['time'].reshape(-1)
    av = z['base_ang_vel_b'][:, 0, :]         # [wx, wy, wz]
    lv = z['base_lin_vel_b'][:, 0, :]         # [vx, vy, vz]
    wtgt = z['wheel_target'][:, 0, :]         # [FR, FL, RR, RL]
    wdq = z['wheel_dq'][:, 0, :]              # [FR, FL, RR, RL]
    fz = z['wheel_contact_w'][:, 0, :, 2]     # [FR, FL, RR, RL]
    ee = z['ee_hybrid_pos'][:, 0, :]          # [x, y, z] in m
    ee_tgt_cm = z['ee_target_hybrid_cm'][:, 0]
    est_f = z['est_f_ee_local'][:, 0, :]
    f_ext = z['f_ext_local'][:, 0, :]
    gq = z['gripper_q'][:, 0, 0] if 'gripper_q' in z.files else None
    gt = z['gripper_target'][:, 0, 0] if 'gripper_target' in z.files else None

    windows = {}
    for wname, t0, t1 in FORCE60N_BUZZ_WINDOWS:
        m = (t > t0 + 1e-6) & (t <= t1 + 1e-6)
        wx_pk, wx_hz, wx_rms = _fft_4_8_peak_and_rms(av[m, 0])
        wy_pk, wy_hz, wy_rms = _fft_4_8_peak_and_rms(av[m, 1])
        vy_pk, _, vy_rms = _fft_4_8_peak_and_rms(lv[m, 1])
        fz_rl_pk, fz_rl_hz, fz_rl_rms = _fft_4_8_peak_and_rms(fz[m, 3])
        wtgt_rmss = [_fft_4_8_peak_and_rms(wtgt[m, wi])[2] for wi in range(4)]
        wtgt_fl_pk, _, wtgt_fl_rms = _fft_4_8_peak_and_rms(wtgt[m, 1])
        # EE 3D high-frequency 4-8 Hz RMS (in mm)
        ee_x_rms = _fft_4_8_peak_and_rms(ee[m, 0])[2] * 1000.0
        ee_y_rms = _fft_4_8_peak_and_rms(ee[m, 1])[2] * 1000.0
        ee_z_pk, ee_z_hz, ee_z_rms_m = _fft_4_8_peak_and_rms(ee[m, 2])
        ee_z_rms = ee_z_rms_m * 1000.0
        ee_3d_hf_mm = float(np.sqrt(ee_x_rms ** 2 + ee_y_rms ** 2 + ee_z_rms ** 2))
        z_flips = _sign_flips_per_s(ee[m, 2], dt=0.02)
        f_err = est_f[m] - f_ext[m]
        est_f_rmse = float(np.sqrt(np.mean(np.sum(f_err ** 2, axis=-1))))

        windows[wname] = {
            't_range_s': [t0, t1],
            'FzRL_hf_4_8hz_rms_N': fz_rl_rms,
            'FzRL_hf_4_8hz_pk_N': fz_rl_pk,
            'FzRL_hf_pk_hz': fz_rl_hz,
            'FzRL_std_N': round(float(np.std(fz[m, 3])), 3),
            'FzR_sum_std_N': round(float(np.std(fz[m, 2] + fz[m, 3])), 3),
            'wtgt_hf_4_8hz_rms_mean': round(float(np.mean(wtgt_rmss)), 5),
            'wtgt_FL_hf_4_8hz_rms': wtgt_fl_rms,
            'wtgt_FL_hf_4_8hz_pk': wtgt_fl_pk,
            'wtgt_span_mean': round(float(np.mean(np.max(wtgt[m], axis=0) - np.min(wtgt[m], axis=0))), 4),
            'wdq_rms': round(float(np.sqrt(np.mean(wdq[m] ** 2))), 4),
            'wy_hf_4_8hz_rms': wy_rms,
            'wy_hf_4_8hz_pk': wy_pk,
            'wy_hf_pk_hz': wy_hz,
            'wx_hf_4_8hz_rms': wx_rms,
            'wx_hf_4_8hz_pk': wx_pk,
            'vy_hf_4_8hz_rms': vy_rms,
            'EE_pos_hf_3d_mm': round(ee_3d_hf_mm, 3),
            'EE_z_hf_mm': round(ee_z_rms, 3),
            'EE_z_hf_pk_mm': round(ee_z_pk * 1000.0, 3),
            'EE_z_hf_pk_hz': ee_z_hz,
            'EE_z_std_mm': round(float(np.std(ee[m, 2]) * 1000.0), 3),
            'z_flips_per_s': z_flips,
            'ee_tgt_err_mean_cm': round(float(np.mean(ee_tgt_cm[m])), 3),
            'est_f_rmse_N': round(est_f_rmse, 3),
        }

    m45_60 = (t > 45.0 + 1e-6) & (t <= 60.0 + 1e-6)
    gripper_audit = None
    if gq is not None and gt is not None:
        gripper_audit = {
            'full_0_60s_target_abs_max_rad': round(float(np.max(np.abs(gt))), 6),
            'full_0_60s_q_abs_max_rad': round(float(np.max(np.abs(gq))), 6),
            'window_45_60s_target_abs_max_rad': round(float(np.max(np.abs(gt[m45_60]))), 6),
            'window_45_60s_q_abs_max_rad': round(float(np.max(np.abs(gq[m45_60]))), 6),
            'window_45_60s_q_mean_rad': round(float(np.mean(gq[m45_60])), 6),
            'held_closed_0_60s': bool(np.max(np.abs(gt)) < 1e-5 and np.max(np.abs(gq)) < 0.05),
        }
    z.close()
    return {
        'run_dir': str(run_dir),
        'windows': windows,
        'gripper_audit': gripper_audit,
    }


def main():
    assert not os.environ.get('UNIFP_GPU_UUID', '').strip()
    assert os.environ.get('CUDA_VISIBLE_DEVICES', None) == ''
    manifest = json.loads(Path(os.environ['UNIFP_GATE_C_MANIFEST']).resolve(strict=True).read_text())
    out_path = Path(manifest['out_json']).resolve()

    out = {'force60n_2_13s_buzz': {}, 'simdemo60_p5_chatter': {}, 'models': {}}
    for mname, trajs in manifest['models'].items():
        out['models'][mname] = {}
        for tname, rdir in trajs.items():
            if rdir and Path(rdir).is_dir() and (Path(rdir) / 'trace.npz').is_file():
                out['models'][mname][tname] = analyze_base_trace(Path(rdir), tname)
                if tname == 'force_compliance60n_60':
                    out['force60n_2_13s_buzz'][mname] = analyze_force60n_parked_buzz(Path(rdir))
                elif tname == 'author_simdemo60':
                    out['simdemo60_p5_chatter'][mname] = analyze_simdemo60_p5_chatter(Path(rdir))
    write_json(out_path, out)
    print('GATE_C_ANALYSIS_DONE out=%s' % out_path, flush=True)
    print('=== FORCE60N 2-13s PARKED & LIGHT-LOAD 6.0 Hz BUZZ FORENSICS ===')
    for wname in ('P0_2_5s', 'P1_X_6_9s', 'P1_Y_10_13s', 'combined_2_13s'):
        print(f'--- {wname} ---')
        for mname, d in out['force60n_2_13s_buzz'].items():
            w = d['windows'][wname]
            print(
                '  %-16s | FzRL_hf=%5.2fN (std=%5.2f) | wtgt_hf=%.4f (FL=%.4f) | wy_hf=%.4f wx_hf=%.4f | EE_hf3D=%5.2fmm (z=%4.2fmm) | zFlips=%5.2f/s | ee=%.2fcm estF=%.2fN'
                % (
                    mname, w['FzRL_hf_4_8hz_rms_N'], w['FzRL_std_N'],
                    w['wtgt_hf_4_8hz_rms_mean'], w['wtgt_FL_hf_4_8hz_rms'],
                    w['wy_hf_4_8hz_rms'], w['wx_hf_4_8hz_rms'],
                    w['EE_pos_hf_3d_mm'], w['EE_z_hf_mm'], w['z_flips_per_s'],
                    w['ee_tgt_err_mean_cm'], w['est_f_rmse_N'],
                )
            )
    print('=== SIMDEMO60 P5 (26-30s) REGRESSION CHECK ===')
    for mname, d in out['simdemo60_p5_chatter'].items():
        w = d['window_26_30s']
        print(
            '  %-16s | wx48=%.4f wy48=%.4f vy48=%.4f | wtgtFL_48rms=%.3f (span=%.2f) | FzRL_std=%4.1f | wz25_30=%+.3f'
            % (
                mname, w['wx_4_8hz_pk'], w['wy_4_8hz_pk'], w['vy_4_8hz_pk'],
                w['wtgt_FL_4_8hz_rms'], w['wtgt_FL_span'], w['Fz_RL_std'], w['wz_mean_25_30s'],
            )
        )


if __name__ == '__main__':
    main()
