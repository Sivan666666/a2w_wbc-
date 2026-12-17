# 有效配置与环境

最终参数以evidence中各run的effective-config.json、environment.npz/initialization.npz和launch.json为准，不能只把类配置中未使用字段当作生效行为。训练JSON包含recipe、实际导入路径、缓存路径、关节映射、固定组件过滤方案及首末actor加载属性；初始化数组保存全部环境的质量/COM扰动、摩擦和马达乘数。评测另存完整地形与初始观测/状态。

本轮使用原独立环境：Python3.8.20、NumPy1.23.5、Torch2.3.1+sm120；Isaac Gym安装元数据标记1.0.preview3，实际gym_38.so的SHA单独归档。运行的是GPU PhysX，不是Isaac Sim。CPU核验已确认环境类、PPO、ActorCritic均导入本轮训练工作区；未初始化CUDA。环境脚本限定项目根、库/缓存与临时路径，CPU/BLAS及编译并行度2。

训练保留原网络[512,256,128] ELU、24控制步、5epochs×4 minibatches、gamma=.99、GAE lambda=.95、clip=.2、entropy=.01、value_coef1、max_grad_norm1、adaptive LR/desired_KL=.01、估计器LR1e-5及双Adam。原适应器reported loss仍额外除64，未改更新本体。PPO初始LR1e-3；10000时实际LR1e-5，最终实际LR2.25e-5，均由原规则演化。

训练名义物理dt5ms、decimation4，控制20ms；4096环境、seed1、20000更新。原粗糙平地、任务目标采样、摩擦/质量/COM/马达随机化、观测噪声、重置扰动与8秒周期速度推搡保留。原命令范围vx±.6m/s、vy±.4m/s、yaw±.6rad/s，5秒重采样、停走概率.3。末端球坐标范围、1–3秒轨迹和.5–2秒保持沿原代码。力指令和外力各轴采样范围±60N，概率及波形沿原代码；门限global_steps>192000。控制/姿态新增项详见DIFFERENCES和CONTRACT。

原协议评测64环境×60秒含5秒预热，seed1/2/3，学生确定性均值，无权重更新；关闭直接修改底盘速度的周期推搡，其他原随机化/噪声保留。无施力global_steps置0，施力置192001，两条件均停走概率.3。新模型只新增六组，旧模型未重新运行。

固定序列32×90秒、seed1，速度/末端轨迹与施力开关见sequence.json；保留20秒名义回合及真实重置，不将连续文件误写为无重置单回合。仅45秒后启用原施力采样器，绝对仿真步数4500，录像2250帧。

数据采样/测量与坐标约定见CONTRACT。当前夹爪目标固定−.785rad；提供独立目标入口不代表本轮验证了任意上层夹爪指令或接触能力。
