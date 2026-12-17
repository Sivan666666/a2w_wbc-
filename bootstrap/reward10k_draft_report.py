"""Produce measured report tables only after all bounded evidence analyses finish."""
import json,sys
from pathlib import Path
ROOT=Path('/data/zyf/unifp');CODE=Path(__file__).resolve().parents[1];P='a2wz1-reward10k'
def read(p):return json.loads(Path(p).read_text())
def fmt(v):return '无样本' if v is None else '%.4f'%v
def table(headers,rows):return '| '+' | '.join(headers)+' |\n|'+'|'.join(['---']*len(headers))+'|\n'+''.join('| '+' | '.join(map(str,r))+' |\n' for r in rows)
def main():
 assert read(ROOT/'runs'/(P+'-postprocess.json'))['completed']
 out=Path(sys.argv[1]) if len(sys.argv)>1 else CODE/'docs'/P;out.mkdir(parents=True,exist_ok=True);pipeline=read(ROOT/'runs'/(P+'-pipeline.json'));audit=read(ROOT/'runs'/(P+'-completion-audit-01/result.json'));qa=read(ROOT/'runs'/(P+'-video-qa-01/result.json'))
 rows=read(ROOT/'runs'/(P+'-tables-01/per-group.json'));agg=read(ROOT/'runs'/(P+'-tables-01/aggregate-m10000.json'));old=read(ROOT/'deliveries/a2wz1-physical-rand10k-20261124/results/evaluation/aggregate-m10000.json')
 events=read(ROOT/'runs'/(P+'-contact-tables-01/events.json'));details=read(ROOT/'runs'/(P+'-contact-tables-01/motion-contact.json'))
 fields=[('xy','XY m/s'),('yaw','yaw rad/s'),('raw_position','原始位置m'),('offset_position','偏移位置m'),('orientation','姿态rad'),('force_all','力估计全部N'),('force_nonzero','非零标签力估计N'),('force_zero','零标签力估计N'),('four_load_percent','四轮带载%')]
 text='# UniFP底盘／腿轮奖励适配：结果报告\n\n10000次训练、15组评测和一段90秒录像的实测结果。采用建议由执行者结合下列原始证据填写，不由完成标志自动判断。\n\n'
 text+='## 实际设置与验证\n\n基线为a2wz1-physical-rand10k-20261124 / d94aecd，仅适配奖励组合，粗糙地面、自碰撞、固定组件过滤、三类随机化、执行器、初态与噪声保持。训练保留周期速度推搡，评测依原协议关闭。末端柔顺位置、姿态及臂正则保持；详见REWARD_MAPPING.md。高度奖励沿外部原公式使用世界z，不改为新的地形相对高度奖励。\n\n'
 text+='CPU逐项执行外部归档公式与本轮实现对照；实际训练抽样奖励由独立NumPy公式重算，权重含控制dt，结果在reward-formula-audit。训练与全部评测配置、碰撞及实际随机化回读在runtime-contract-audit与completion-audit。\n\n'
 text+=f"训练在线样本983,040,000，双Adam各200,000步；训练非超时结束{audit['training_failures']}次、全部结束{audit['training_endings']}次，短回合/运动覆盖停止计数最大分别{audit['max_short_loop_streak']}/{audit['max_missing_motion_streak']}。首次非零施力在8001更新，前8000更新无末端外力/力指令；底盘显式施力为零，速度推搡不属于外力张量。\n\n"
 text+='## 检查点曲线（seed1）\n\n所有数值为RMSE，四轮列是Fz>5N比例。M≤8000施力评测是未经施力训练测试，不作为已训练施力基线。\n\n'
 text+=table(['M','条件']+[label for _,label in fields]+['倾倒/结束'],[[r['checkpoint'],r['condition']]+[fmt(r[k]) for k,_ in fields]+[f"{r['failures']}/{r['endings']}"] for r in rows if r['seed']==1 and r['condition']!='sequence'])
 text+='\n![检查点](../results/evaluation/checkpoints.png)\n\n## M10000与上轮同协议比较\n\n各值为三个评测seed均值±样本标准差。两个系统都从头10000更新、seed1；这三个seed是评测重复，不是独立训练。\n\n'
 def cell(group,k):
  d=group[k];return '无样本' if d is None else fmt(d['mean'])+' ± '+fmt(d['sd'])
 text+=table(['指标','旧无施力','新无施力','旧施力','新施力'],[[label,cell(old['noforce'],k),cell(agg['noforce'],k),cell(old['force'],k),cell(agg['force'],k)] for k,label in fields])
 text+='\n每个同迭代检查点及条件的旧/新/差值见results/evaluation/same-checkpoint-comparison.json；姿态/高度、分组运动、轮位、平顺性、低载及地形间隙的完整旧/新并列见results/posture/same-checkpoint-posture-contact.json；不以仅最终模型比较替代早期退化。初始化网络与冻结环境数组的实测比对见initial-network-check.json，物理轨迹并非严格配对，不能拆分归因于某一个奖励项。\n\n![同协议比较](../results/evaluation/system-comparison.png)\n\n'
 text+='## 行驶、转向、停车、平顺性与轮位\n\n分类按输入命令，不把“行驶”分类视为已经实现纯滚行。停车段的末端目标仍依原任务运动；本轮未增加静态末端保持专用测试。所有检查点分组细表见CHECKPOINT_DETAILS.md和results/contact/motion-contact.json。腿参与允许存在，但没有证据时不将长抬轮解释为必要迈步。\n\n'
 for cond in ('noforce','force'):
  rr=[r for r in rows if r['checkpoint']==10000 and r['condition']==cond]
  def mean(fn):return sum(fn(r) for r in rr)/len(rr)
  text+=f"{cond}：世界XY加速度RMS {mean(lambda r:r['smoothness']['world_xy_acc_RMS_m_s2']):.4f} m/s²，轮速相邻步变化RMS {mean(lambda r:r['smoothness']['wheel_speed_delta_RMS_rad_s']):.4f} rad/s（排除跨重置）。轮位按FL/FR/RL/RR记录在各组原始汇总。\n\n"
 text+='## 低载、间隙与长事件\n\nFz≤5N不等同离地；几何间隙使用原URDF网格与高度场邻域上下界，不是PhysX原生接触对。长事件跨重置切断，几何长抬轮排除回合前1秒。\n\n'
 final_names={r['run'] for r in rows if r['checkpoint']==10000}
 for e in sorted([e for e in events if e['run'] in final_names],key=lambda e:e['duration_s'],reverse=True)[:6]:
  text+=f"- {e['run']}，env{e['env_id']}/{e['wheel']}，{e['kind']} {e['start_s']:.2f}–{e['end_s']:.2f}s（{e['duration_s']:.2f}s）；起始回合年龄{e['episode_age_start_s']:.2f}s，间隙下界最大{max(e['geometric_gap_lower_range_m']):.3f}m，窗口外力模最大{e['external_force_max_N']:.2f}N。\n"
 text+='\n全部事件和数据绑定见results/contact/events.json及原始NPZ；包含早期模型退化和最终序列。\n\n![低载](../results/contact/longest-low-load.png)\n\n## 固定序列与证据限制\n\n'
 seq=next(r for r in rows if r['condition']=='sequence');text+=f"序列32环境×90秒，{seq['failures']}次倾倒/{seq['endings']}次结束；XY/yaw RMSE {seq['xy']:.4f}m/s/{seq['yaw']:.4f}rad/s，原始/偏移位置{seq['raw_position']:.4f}/{seq['offset_position']:.4f}m，姿态{seq['orientation']:.4f}rad。录像完整解码{qa['frames_decoded']}帧、25fps；只显示env0，不能替代32环境统计。\n\n"
 text+='原始目标误差和力偏移目标误差分别报告，后者不是直接力跟踪精度；估计误差对齐输入观测的注入外力标签，不是接触传感器读数。底盘无显式注入力，不能据其估计误差证明底盘抗力能力。只有一个训练seed，控制边界不覆盖所有5ms峰值，夹爪目标固定。无实机、接触操作或WC4集成。完整原始证据和权重留服务器，本地轻量交付；完成后停止、交独立审查。\n'
 (out/'REPORT.md').write_text(text)
 detail='# 全检查点分组详情\n\n'
 for r,d in zip(rows,details):
  detail+=f"## M{r['checkpoint']} {r['condition']} seed{r['seed']}\n\n"
  detail+=table(['分组','XY RMSE','yaw RMSE','原始EE','偏移EE','姿态','四轮带载比例'],[[k]+[fmt(d['regimes'][k].get(x)) for x in ['xy_vector_RMSE_m_s','yaw_RMSE_rad_s','raw_ee_position_vector_RMSE_m','force_offset_ee_position_vector_RMSE_m','ee_orientation_angle_RMSE_rad','four_wheel_contact_fraction']] for k in ('roll','turn','stop')])
  detail+='\n完整指标原字段：\n\n```json\n'+json.dumps({'regimes':d['regimes'],'smoothness':d['smoothness'],'wheel_position_body_mean_m':r['wheel_position_body_mean_m'],'leg_velocity_rms':d['leg_velocity_rms'],'geometric_gap_above_2cm_after_age1s_axis_percent':d['geometric_gap_above_2cm_after_age1s_axis_percent']},indent=2)+'\n```\n\n'
 (out/'CHECKPOINT_DETAILS.md').write_text(detail)
 models=audit['models'];(out/'RECOVERY.md').write_text('# 检查点与恢复边界\n\n本轮从随机初始化起步，未复用取消轮次或任何历史训练权重。version2保存模型、双Adam、学习率、任务/课程计数和累计日志；物理状态/RNG轨迹不承诺连续。恢复/扩展需新任务，不自动续训。\n\n'+table(['更新','SHA256'],[[m['iteration'],m['sha256']] for m in models]))
 print('Draft reports generated; measured interpretation and visual QA still required')
if __name__=='__main__':main()
