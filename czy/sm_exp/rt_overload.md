# F1 Super29 髋部负载闭环回归测试

该测试用于比较新策略和历史版本在相同压力条件下的表现。MuJoCo 以 1 kHz 推进，策略以 50 Hz 运行。先执行 1.5 s 的 pd_stand，从 RT 接管起等待 5 s，再给 0.60 m/s 前进指令 5 s，含约 1.2 s 的加速段。保留原有保护、力矩限幅和 2 ms 策略延迟。仿真在前进结束时截止，不评价减速和停步。仿真无需任何真机记录。

## 下次导出后使用

在仓库根目录执行。将示例中的模型目录换成包含 `super_29.onnx` 与 `params.yaml` 的新目录。每次指定独立的输出目录，避免同名结果被覆盖。

```powershell
python -B tools/stress_f1_rt_overload.py --models czy/deploy/F1_weilai/src/module/control_module/policy/super_29/v4.4 --out czy/sm_exp/artifacts/rt_check_v44 --check
```

默认保留 combined 和 hard_contact 两种场景。全范围测试用下节的 `--sweep`。加 `--check` 后，任一场次发生保护、跌倒、未完成、稳定前进段平均速度低于 0.45 m/s，或等待、加速、恒速任一阶段八个髋膝关节中任一关节原始需求超过 100 N·m，均打印 REVIEW 并返回 1。速度从前进开始后 1.5 s 起统计。两条数值线仅用于回归筛查，不能用于判断真机电气安全。

## 髋膝与踝参考角扫描

以下三条命令复现[264 场实验及下一轮方案](exp_sm_f1.md#rt_overload_range)。每次指定新目录。去掉 `--check` 仍会输出所有数据和 flags。加上后有筛查命中时预期返回 1。

```powershell
python -B tools/stress_f1_rt_overload.py --models 4.3 4.4 4.41s --sweep --seeds 17 42 93 --out czy/sm_exp/artifacts/rt_rerun/range
python -B tools/stress_f1_rt_overload.py --models 4.3 4.4 4.41s --profiles small_negative small_positive pitch_pair_only nominal_waist no_imu_bias baseline --seeds 17 42 93 --out czy/sm_exp/artifacts/rt_rerun/controls
python -B tools/stress_f1_rt_overload.py --models 4.3 4.4 4.41s --profiles leg056_ank+050 leg058_ank+050 --seeds 101 202 303 404 505 --out czy/sm_exp/artifacts/rt_rerun/repeat --check
```

- `--sweep` 与 `--profiles` 互斥。扫描髋膝输出比例 0.56、0.58、0.65、1.00 与双踝 Pitch 参考角增量 −0.05、−0.025、0、+0.025、+0.05 rad 的笛卡尔积。固定腰 Pitch 输出比例 0.75、IMU 偏置 +3.5°、足底摩擦 0.6。单点名称中的数字分别表示百分比和毫弧度，`leg058_ank+050` 对应原 combined。
- `small_negative`、`small_positive` 分别把 combined 的踝增量改成 −0.01、+0.01 rad。`pitch_pair_only` 仅在两侧髋 Pitch 使用 0.58，其余六个髋膝轴维持 1.00。`nominal_waist` 仅将腰 Pitch 恢复至 1.00。
- 新版 NPZ 按 `joints` 存八个髋膝关节，读取历史六髋文件也应按名称取列。summary.csv 保留左髋字段，增加 wait、ramp、walk 三阶段的八关节力矩、峰值关节及累计超线毫秒数。flags 同时保留左髋历史标记，统计场次数时对同一行去重。
- by_condition.csv 中 pre_fall 统计接管前 50 Hz 记录里骨盆倾角超过 55° 或高度低于 0.35 m 的场次。completed 排除这些场次和未完成场次。其余计数和力矩仅针对完成场次，力矩和时长取组内最大值，均速取组内平均值。无完成场次时峰值留空。

## 复跑 2026-12-12 基准

```powershell
python -B tools/stress_f1_rt_overload.py
python -B tools/stress_f1_rt_overload.py --profiles baseline transmission_only ankle_only no_imu_bias --seeds 17 42 93 --out czy/sm_exp/artifacts/rt_overload_20261212/ablation
```

默认输出在 `czy/sm_exp/artifacts/rt_overload_20261212/paired`。manifest.json 记录模型哈希、MuJoCo 版本、场景及种子。summary.csv 每个场次一行，单场 CSV 包含 50 Hz 姿态和步态，NPZ 保存 1 kHz 髋部数据。先按 valid 掩码剔除触发保护或跌倒后的帧。walk 表示 cmd_vx 达到 0.60 m/s 的时段，lp 为左髋俯仰，lr 为左髋横滚。gt100_ms 和 gt_limit_ms 是累计毫秒数。

| 场景 | 髋膝输出比例 | 腰 Pitch 输出比例 | 双踝 Pitch 参考角增量 | 足底摩擦 | 接触时间常数 | IMU 加速度俯仰偏置 |
|---|---:|---:|---:|---:|---|---:|
| baseline | 1 | 1 | 0 | 0.6 | 默认 | +3.5° |
| transmission_only | 0.58 | 0.75 | 0 | 0.6 | 默认 | +3.5° |
| ankle_only | 1 | 1 | 0.05 rad | 0.6 | 默认 | +3.5° |
| combined | 0.58 | 0.75 | 0.05 rad | 0.6 | 默认 | +3.5° |
| hard_contact | 0.60 | 0.75 | 0.04 rad | 1.1 | 10 ms | +3.5° |
| no_imu_bias | 0.58 | 0.75 | 0.05 rad | 0.6 | 默认 | 0° |

双踝参考角通过 qpos0 修改，因此在同一关节读数下实际几何转角减小。输出比例通过 MuJoCo 的 actuator_gear 在指令限幅后施加。原始需求 demand_nm 是 PD 计算量，实际广义力 applied_nm 为限幅后乘输出比例。两者都不能直接充当 50 Hz 的真机电流反馈。脚踝和接触偏差是压力假设，未通过实物标定。hard_contact 同时调整多项参数，不能把结果归因于地面硬度。

## 已验证的现象

- 开发种子为 42，初步复核使用 17 和 93，固定场景后追加 101、202、303、404、505。随机种子改变模拟 IMU 噪声，未覆盖所有物理参数的不确定性。
- combined 两个版本均 8/8 走完。4.3 左髋 Pitch 需求峰值 101.85～116.37 Nm，发生在 6.962～6.982 s。4.4 为 67.81～86.24 Nm。4.3 在 baseline、transmission_only、ankle_only 的三个种子中峰值分别不超过 40.48、53.21、61.28 Nm。
- hard_contact 中 4.3 有 4/8 触发倾角保护，4.4 为 0/8。4.3 种子 42 在 9.533 s 达到 136.18 Nm，超过 130 Nm 累计 31 ms，实际施加 78 Nm，恒速段最大骨盆倾角 20.37°。峰值时刻与真机接近，但倾角明显偏大，其他种子没有稳定重复这一峰值。
- no_imu_bias 中 4.3 三次均在等待阶段触发倾角保护，4.4 三次均走完。未到恒速段的场次不能按零负载处理。

## 推断边界与训练使用

可选运行 `python -B tools/estimate_f1_pitch_moment.py` 读取 12 月 11 日五份 CSV，使用上身 IMU 比力与关节反馈估算双髋俯仰合力矩。在上身无未知外力的假设下，利用两髋共轴的虚功关系消去足底接触。平滑后回归斜率约 0.56～0.65，存在非零截距，依赖 IMU 位置、惯量、摩擦和采样同步。不能据此标定单个电机或直接调整真机 Kt。将比例扩展到髋部其他轴和膝部是压力假设。

建议把以上固定场景留作检查点回归。训练端另做随机化实验，记录限幅前的各髋膝 PD 需求、峰值持续时间和速度。可试验对各关节超过归一化需求阈值的部分施加平方惩罚，同时保留速度和姿态指标。不要只用限幅后的广义力作为奖励依据。用新种子、相邻物理参数及其他速度指令独立验证。当前未修改训练奖励或真机参数。
