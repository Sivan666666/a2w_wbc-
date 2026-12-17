"""Produce descriptive tables from the three arms' frozen-protocol analyses."""

import json
import sys
from pathlib import Path
from statistics import mean

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
from bootstrap.full_task_train import write
from bootstrap.support10k_contract import END, RECIPES, arm_prefix

RUNS = CODE.parent/'runs'


def read(path):
    return json.loads(path.read_text())


def num(value, digits=3):
    return '无样本' if value is None else f'{value:.{digits}f}'


def table(headers, rows):
    parts = [headers, ['---']*len(headers), *rows]
    return '\n'.join('| '+' | '.join(map(str,row))+' |' for row in parts)


def reduce_group(rows, kind, sub):
    groups = [row[kind]['stats'][sub] for row in rows if row[kind]['stats'][sub]['rows']]
    if not groups:
        return None
    poses = [g['wheel_pose'] for g in groups]
    rms = ('mirror_xy_error_RMS_m','tilt_RMS_deg','parallel_RMS_deg','width_band_joint_fraction',
           'width_band_front_only_fraction','width_band_rear_only_fraction','width_band_neither_fraction')
    means = {field:mean(p[field] for p in poses) for field in rms}
    for field in ('signed_front_rear_width_mean_m','signed_front_rear_in_width_band_fraction'):
        means[field] = [mean(p[field][axis] for p in poses) for axis in (0,1)]
    for field in ('mean_height_m','in_band_fraction','four_wheel_low_gap_fraction','all_wheel_fz_gt_5_fraction'):
        means[field] = mean(g[field] for g in groups)
    means['longest_geometric_air_in_group_s'] = max(g['longest_geometric_air_in_group_s'] for g in groups)
    for field in ('rows','non_timeout_ends','all_ends'):
        means[field] = sum(g[field] for g in groups)
    for bucket in ('tracking','wheel_motion'):
        values = {f: [g[bucket].get(f) for g in groups if g[bucket].get(f) is not None]
                  for f in groups[0][bucket] if isinstance(groups[0][bucket][f],(int,float,type(None)))}
        means[bucket] = {f:mean(sequence) if sequence else None for f,sequence in values.items()}
    return means


def final_summaries(data):
    out = {}
    scenarios = ('all','stand','straight','turn','with_external_force',
                 'stand_with_external_force','straight_with_external_force','turn_with_external_force')
    for label, rows in data.items():
        for condition in ('noforce','force'):
            subset = [r for r in rows if r['current']['key'].startswith(f'M{END}-{condition}-')]
            out.setdefault(label,{})[condition] = {s:reduce_group(subset,'current',s) for s in scenarios}
    available = next((rows for rows in data.values() if any(
        row['current']['key']==f'M{END}-force-s3' for row in rows)),None)
    if available:
        out['parent-B-M9000'] = {}
        for condition in ('noforce','force'):
            rows = [r for r in available if r['reference'] and r['current']['key'].startswith(f'M{END}-{condition}-')]
            out['parent-B-M9000'][condition] = {s:reduce_group(rows,'reference',s) for s in scenarios}
    return out


def per_group(data):
    records = []
    for variant,groups in data.items():
        for row in groups:
            c = row['current']
            stats = c['stats']['all']
            tr, w = stats['tracking'], stats['wheel_motion']
            wp = stats['wheel_pose']
            records.append([variant,c['key'],int(c['has_force_training']),
                *[num(wp[f]) for f in ('mirror_xy_error_RMS_m','tilt_RMS_deg','parallel_RMS_deg')],
                '/'.join(num(x) for x in wp['signed_front_rear_width_mean_m']),
                num(wp['width_band_joint_fraction']*100,1),
                num(stats['mean_height_m']),num(c['stats']['long_geometric_air']['max_seconds'],2),
                num(tr['xy_RMSE_m_s']),num(tr['yaw_RMSE_rad_s']),num(tr['ee_raw_RMSE_m']),num(tr['ee_offset_RMSE_m']),
                num(tr['ee_orientation_RMSE_rad']),num(tr['force_nonzero_label_RMSE_N']),num(tr['force_zero_label_RMSE_N']),
                num(w['target_delta_RMS_rad_s']),num(w['actual_delta_RMS_rad_s']),num(w['velocity_tracking_RMSE_rad_s']),
                f"{stats['non_timeout_ends']}/{stats['all_ends']}"])
    return table(('配方','评测组','已施力训练','镜像 m','轴倾 °','轴对 °','前/后宽 m','双轴带内 %','均高 m','几何最长 s',
                  'XY m/s','yaw rad/s','末端原始 m','末端偏移 m','姿态 rad','非零力 N','零标签力 N',
                  '轮目标步差 rad/s','实际轮速步差 rad/s','轮跟踪 RMSE rad/s','非超时/全部结束'),records)


def by_scenario(data):
    records = []
    for variant, conditions in data.items():
        for condition, groups in conditions.items():
            for scenario, row in groups.items():
                if not row:
                    continue
                wp, tr = row['wheel_motion'], row['tracking']
                records.append([variant,condition,scenario,row['rows'],
                    '/'.join(num(x) for x in row['signed_front_rear_width_mean_m']),
                    '/'.join(num(x*100,1) for x in row['signed_front_rear_in_width_band_fraction']),
                    num(row['width_band_joint_fraction']*100,1),
                    num(row['mirror_xy_error_RMS_m']),num(row['tilt_RMS_deg']),num(row['parallel_RMS_deg']),
                    num(row['mean_height_m']),num(row['longest_geometric_air_in_group_s'],2),
                    num(tr['xy_RMSE_m_s']),num(tr['yaw_RMSE_rad_s']),
                    num(wp['target_delta_RMS_rad_s']),num(wp['actual_delta_RMS_rad_s']),num(wp['velocity_tracking_RMSE_rad_s'])])
    return table(('配方','协议','场景','行数','前/后宽 m','前/后宽带内 %','双轴带内 %','镜像 m','轴倾 °','轴对 °','均高 m',
                  '几何最长 s','XY m/s','yaw rad/s','目标步差 rad/s','实际步差 rad/s','轮跟踪 RMSE rad/s'),records)


def main():
    out = Path(sys.argv[1])
    out.mkdir(exist_ok=False)
    by_arm = {arm:read(path) if path.is_file() else []
              for arm in RECIPES for path in [RUNS/(arm_prefix(arm)+'-analysis-01')/'groups.json']}
    summaries = final_summaries(by_arm)
    write(out/'summary.json',{'group_counts':{arm:len(rows) for arm,rows in by_arm.items()},
        'final_conditions':summaries,'comparison':'D/E/F same budget and seed; parent B M9000 vs candidate M10000 is descriptive; M7000/M8000/M9000 have same-iteration B traces.'})
    (out/'TABLES.md').write_text('# 检查点评测与轮速平顺性\n\n'+per_group(by_arm)+'\n')
    (out/'WHEEL_POSE.md').write_text('# 最终策略分场景对照\n\n'
        'D、E、F 为同预算 M10000，父交付 B M9000 作描述对照。各评测 seed 等权，行数及结束数合计。双轴带内按同一环境同一控制步计算。'
        '分组轮速步差只统计连续留在本分组且未跨重置的控制步；轮速跟踪为各轴实际速度减限幅后目标的 RMSE。'
        '分组离地窗口在退出分组或重置时截断。站立、直行、转向取指令分类，实际受力按末端注入外力模长。'
        '分位数、分轮数据、末端和力估计指标留各方案 groups.json。\n\n'+by_scenario(summaries)+'\n')
    print({arm:len(groups) for arm,groups in by_arm.items()})


if __name__ == '__main__':
    main()
