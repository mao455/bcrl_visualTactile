"""Render the completed cleanup evidence as HTML, plain text and structured JSON."""
import datetime as dt
import html
import json
import os
from pathlib import Path
import subprocess

BASE = Path(__file__).resolve().parent
BC = BASE.parents[2]
HOME = BC.parent.parent
G = 1024**3


def load(name):
    return json.loads((BASE / name).read_text())


def gib(value):
    return f"{value / G:,.3f}"


def tstamp(value):
    return dt.datetime.fromtimestamp(value, dt.timezone(dt.timedelta(hours=8))).isoformat(timespec="seconds")


def du_file(name):
    result = {}
    for line in (BASE / name).read_text().splitlines():
        amount, sep, path = line.partition("\t")
        if sep and amount.isdigit():
            result[path] = int(amount)
    return result


before = json.loads((BC / "outputs/diagnostics/disk_usage_20261121_01/SUMMARY.json").read_text())
formats = load("filetypes_after.json")
verification = load("final_verification.json")
now = dt.datetime.now(dt.timezone(dt.timedelta(hours=8))).isoformat(timespec="seconds")
stat = os.statvfs(BC)
after = dict(total_bytes=stat.f_blocks * stat.f_frsize,
             used_bytes=(stat.f_blocks-stat.f_bfree)*stat.f_frsize,
             available_to_user_bytes=stat.f_bavail*stat.f_frsize,
             free_unavailable_to_user_bytes=(stat.f_bfree-stat.f_bavail)*stat.f_frsize)
root_du = du_file("system_after_du.tsv")
docs_du = du_file("docs_after_du.tsv")
if (BASE / "dex_after_du.tsv").exists():
    docs_du.update(du_file("dex_after_du.tsv"))
progress_path = BC / "outputs/visuotactile/run/tight_entry_phase_20261121_01/A/training/progress.json"
progress = json.loads(progress_path.read_text())
entry = json.loads(progress_path.with_name("entry_exposure.json").read_text())
cleanup = []
for key, label in [("videos", "BC + small object 普通视频"),
                   ("old_dagger", "明确退休的旧版 DAgger 数值、权重、缓存"),
                   ("dex", "四个 DexAssemble 项目的历史生成产物"),
                   ("dex_source", "Dex 历史生成源码快照及字节码副本")]:
    x = load(key + "_result.json")
    cleanup.append(dict(kind=key, description=label, files=x.get("deleted", x.get("files")),
                        released_allocated_bytes=x["released_allocated_bytes"],
                        skipped=len(x.get("skipped", [])), errors=len(x.get("errors", []))))
dead = load("dead_code_result.json")
dead_rows = [json.loads(line) for line in (BASE / "dead_code_deleted.jsonl").read_text().splitlines()]
cleanup.append(dict(kind="dead_code", description="BC 退休脚本与配置：163 Python + 69 JSON",
                    files=dead["deleted"], selected_allocated_bytes=sum(x["allocated"] for x in dead_rows),
                    released_allocated_bytes=None, skipped=0, errors=0))
released = sum(x["released_allocated_bytes"] or 0 for x in cleanup)
summary = dict(timestamp=now, units="GiB=1024^3 bytes; allocated blocks; no symlink traversal",
               baseline_timestamp=before["timestamp"], filesystem_before=before["filesystem"],
               filesystem_after=after, cleanup=cleanup,
               deleted_files=sum(x["files"] for x in cleanup),
               released_allocated_bytes_confirmed=released,
               small_dead_code_selected_allocated_bytes=sum(x["allocated"] for x in dead_rows),
               verification=verification,
               root_du_visible_bytes=root_du, docs_du_visible_bytes=docs_du,
               filetypes= formats,
               training_snapshot={k: progress[k] for k in ("epoch", "updates", "utc")},
               entry_exposure_summary=entry["summary"],
               limitations=["普通用户 du 有权限缺口，df 为全盘使用量依据",
                            "不同扫描时间且训练仍在写入；目录总量、格式总量与 df 不要求逐字节相等",
                            "目录单独扫描的硬链接去重范围不同，不能跨表直接相加",
                            "未重写 Git 历史、未解包压缩档案删除其中视频",
                            "232个小脚本文件仅记录选中分配量，不将其假定为确切释放量",
                            "旧 ignored 数据与权重删除后不能通过SHA恢复"])
(BASE / "SUMMARY.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")

text_parts = []
html_parts = []


def section(title):
    text_parts.append("\n" + title + "\n" + "=" * len(title))
    html_parts.append("<h2>" + html.escape(title) + "</h2>")


def para(content):
    text_parts.append(content)
    html_parts.append("<p>" + html.escape(content) + "</p>")


def table(headers, rows):
    text_parts.append(" | ".join(headers))
    text_parts.extend(" | ".join(str(x) for x in row) for row in rows)
    html_parts.append("<div class='scroll'><table><thead><tr>" + "".join("<th>"+html.escape(str(x))+"</th>" for x in headers) + "</tr></thead><tbody>" + "".join("<tr>" + "".join("<td>"+html.escape(str(x))+"</td>" for x in row) + "</tr>" for row in rows) + "</tbody></table></div>")


section("系统空间与项目清理报告")
para(f"生成时间 {now}（北京时间）。工作区 {BC}。本轮清理已执行，不是待执行清单。已删除 {summary['deleted_files']:,} 个文件，其中 588,800 个是历史源码/字节码快照副本，不代表这么多个独立算法。四类大文件删除账本确认释放 {gib(released)} GiB；另有 232 个小脚本与配置，选中分配空间 {gib(summary['small_dead_code_selected_allocated_bytes'])} GiB，未额外计入确认释放量。")
para("用户授权范围：两个项目全部普通视频；明确退休的旧版 DAgger；所有 IsaacLab_DexAssemble* 的历史数据、缓存、旧权重与运行记录，并保留可运行源码、配置、资产和当前完整策略需要的最新及配套权重。FingerEye 只有在 small object 不依赖时才能整目录删除；实际核查发现当前直接依赖，因此保留。")

section("1. 全盘空间：清理前后")
table(["指标", f"清理前 {before['timestamp']}", f"清理后 {now}", "单位"], [
    ("ext4 文件系统容量", gib(before["filesystem"]["total_bytes"]), gib(after["total_bytes"]), "GiB"),
    ("已用", gib(before["filesystem"]["used_bytes"]), gib(after["used_bytes"]), "GiB"),
    ("普通用户可用", gib(before["filesystem"]["available_to_user_bytes"]), gib(after["available_to_user_bytes"]), "GiB"),
    ("空闲但普通用户不可用", gib(before["filesystem"]["free_unavailable_to_user_bytes"]), gib(after["free_unavailable_to_user_bytes"]), "GiB"),
])
para(f"全盘普通用户可用空间净增加 {gib(after['available_to_user_bytes']-before['filesystem']['available_to_user_bytes'])} GiB。删除账本与该差值略有不同，因为后台训练、系统缓存和本轮证据仍在写入，清理前后测量也并非同一时刻。当前空间已超过现有运行守卫的 32 GiB 启动门槛与 12 GiB 保留门槛。")
used_pct = after['used_bytes']/after['total_bytes']*100
avail_pct = after['available_to_user_bytes']/after['total_bytes']*100
reserve_pct = 100-used_pct-avail_pct
html_parts.append(f"<div class='disk'><span style='width:{used_pct:.3f}%;background:#5576af' title='已用'></span><span style='width:{avail_pct:.3f}%;background:#339a77' title='普通用户可用'></span><span style='width:{reserve_pct:.3f}%;background:#c5cad4' title='普通用户不可用空闲'></span></div><p class='muted'>蓝：已用；绿：普通用户可用；灰：空闲但普通用户不可用。不是额外的一块硬盘。</p>")
para("机器仅发现一块物理 SSD：ZHITAI TiPlus7100 2TB，2,048,408,248,320 字节。主分区 /dev/nvme0n1p2 挂载 /；EFI /dev/nvme0n1p1 约 1.048 GiB。df 的 1,875.675 GiB 是文件系统容量，厂商标称 2TB 使用十进制，分区、文件系统元数据也占空间。/snap 下多个 loop 设备是同一硬盘上的软件包镜像，不能再累加当成独立磁盘。")
para("95.35 GiB 左右的空闲块不对普通用户开放，主要对应 ext4 保留空间；本轮未调整文件系统保留比例。内存、显存、tmpfs、swap 与 SSD 文件系统容量是不同指标。")

section("2. 实际删除内容与释放量")
table(["类别", "删除文件数", "确认释放 GiB", "跳过", "错误"], [(x["description"], f"{x['files']:,}", gib(x["released_allocated_bytes"]) if x["released_allocated_bytes"] is not None else "小文件另记，未计入确认释放", x["skipped"], x["errors"]) for x in cleanup])
para("普通视频共 4,607 个 .mp4，覆盖 bc+rl_RSS 与 grasp_small_obj，包括位于归档目录中的普通视频文件。删除按 inode/nlink 统计实际释放：同一硬链接文件只有最后一个链接删除时才算释放。扫描不跟随符号链接，未删除链接指向的外部目标。Git pack、压缩档案和 H5 内的传感图像没有被作为普通视频拆除。")
para("旧 DAgger 清理仅限 tight_dagger_20261111_01、tight_dagger_pool_20261111_01、tight_dagger_matched_20261112_01 三个明确退休根下的数值、权重和缓存。6,196 个符号链接未遍历；历史目录中的部分链接可能已经悬空，旧启动入口不再承诺可直接复跑。")
para("Dex 删除覆盖全部四个 IsaacLab_DexAssemble* 项目。保留 canonical source/scripts、当前运行配置和机器人/物体资产；另删除 deliverables 内不被当前合同使用的旧源码快照副本。lamp_final_delivery_20261025 和 lamp_e330_v3_finetune_20261021 的源码保留。两份 run.log 仍被旧 Torch compile worker 打开，已跳过，未终止这些进程。")
para("BC 死代码清理依据当前 tools/visuotactile/configs/tests 的引用及脚本间导入、动态文件名闭包，删除退休 scripts/tight_* 下 163 个 .py 和 69 个 .json；37 个仍被生产、测试或传递依赖引用的脚本/配置保留。它不是按日期或文件名旧就删除。tools/visuotactile 的 286 个生产源码 SHA 保持训练启动时身份；本轮不能据此宣称全项目已经不存在任何死代码。")
para("此前另一批 105 个旧 checkpoint 清理释放约 35.857 GiB，证据在 tight_entryfix_20261121_01/cleanup*。该批发生在本报告清理前基线之前，单独列为历史，不重复加进本轮 329.263 GiB。")

section("3. 为什么保留这些目录、权重和数据")
table(["保留项", "当前实际用途/证据"], [
    ("grasp_small_obj/FingerEyeLab", "根 README 的当前入口就是其 experiments/rax_dexbin_tinyobj/run.py；editable fingereye 安装也指向该目录。run_stage9 → stage9_episode → stage4_episode/round14；物理后端直接读其物体资产。"),
    ("FingerEyePolicy / FingerEyeRW", "原项目的离线策略和真机模块；当前仿真未 import 不能证明它们属于已经退休的 Codex 算法。"),
    ("IsaacLab_DexAssemble-sharpa/source", "isaaclab 与 isaaclab_tasks 的当前 editable 安装解析到这里。BC 与 small object 都使用该运行依赖。"),
    ("最新 Dex G2 checkpoint", "final_g2_20261026.pth，epoch 10 / frame 40960；SHA256 115c71c8639ebce4c4da254b9dceceea80053e19ae89d63be52a4a93cf2ab1f7。"),
    ("Dex 多阶段配套权重/anchor bank", "当前完整策略还需 lamp_upright、E239 bulb final、hood prefix/suffix、E209 natural stroke 及 anchor bank。它们虽不是日期最新的一份，仍是当前运行组件。"),
    ("Dex 一条 reference JSONL", "当前控制器直接把它作为输入，不是仅供回看的历史日志。"),
    ("Adaptive round01 数据与 parent 权重", "当前180条累计训练池及R2起点仍追溯到R1；entry_phase state_data直接链接adaptive round02，不能按“第二次重新采集”推断所有第一轮产物都无用。"),
    ("130-50、冻结R2、当前A/B数据/模型/视觉缓存", "当前入口修复的旧能力参照、匹配重训起点、真实历史和依赖，全部在BC 1605项保护集合中。"),
    (".git 与项目归档", "保存可追溯源码历史与独有旧版本；本轮未重写Git历史，也未据此删除未经逐项证明无用的原始传感数据。"),
])
para("最新 G2 精确路径：/home/CNS2025331827/docs/IsaacLab_DexAssemble-sharpa/deliverables/lamp_e330_v3_finetune_20261021/runs/R1/final_g2_20261026.pth。所有当前多阶段组件的路径、来源配置和哈希见 dex_known_runtime_protected.json；完整保护集合见 dex_protected.json。")
table(["当前 adaptive R1 parent", "SHA256"], [
    ("A DP", "5df541a70b9eab75800fe3ae9cae4700290fbc557605f4f5497523e9d98fa446"),
    ("A Transformer", "48ce7d8d4b3b8a429d807ebf9e8f796fa2ef5c97178b3ba695e3262b21d2750a"),
    ("B DP", "624dae38c80c45ab07f808e8c916b8c2683ac598db4892f04366da408e68755a"),
    ("B Transformer", "b68f21258216c9db069874fd5c69dd5331e259e10401f107f12717c77879b67b"),
])

section("4. 整台电脑的目录剖面")
before_docs = {x['path']:x['allocated_bytes'] for x in before['docs_directories']}
major = [str(BC), str(BC.parent/'grasp_small_obj')] + [str(x) for x in sorted(BC.parent.glob('IsaacLab_DexAssemble*'))]
table(["项目目录", "清理前 GiB", "清理后 GiB", "用途"], [(path, gib(before_docs.get(path,0)), gib(docs_du[path]) if path in docs_du else "见详细du记录", {str(BC):"Tight-Insertion BC/DP + Transformer/adaptive DAgger",str(BC.parent/'grasp_small_obj'):"小物体抓取/灵巧操作、FingerEye仿真及相关数据"}.get(path,"IsaacLab装配源码/运行依赖/最新策略；旧产物已清理")) for path in major])
table(["系统/用户目录", "本次可见占用 GiB", "内容与处理"], [(path, gib(root_du[path]) if path in root_du else "权限缺口/见原始du", desc) for path,desc in [
    ("/home", "用户目录总和；不是额外占一份空间"),
    (str(HOME/'docs'), "各科研工程与数据，主要空间来源"),
    (str(HOME/'miniconda3'), "Python/IsaacSim/IsaacLab环境及二进制依赖，未按缓存整体删除"),
    (str(HOME/'.local'), "用户Python包、Omniverse/IsaacSim运行数据及应用数据"),
    (str(HOME/'.codex'), "Codex配置、会话和插件；未作为无用项目日志整删"),
    (str(HOME/'下载'), "用户下载资料"),
    (str(HOME/'.cache'), "应用缓存，未在无依赖证据时统一删除"),
    (str(HOME/'.config'), "应用设置和状态"),
    ("/usr", "系统程序、共享库、文档；/bin与/lib多为merged-/usr链接，不重复计数"),
    ("/var", "系统日志、包管理和服务状态"),
    ("/tmp", "编译/仿真/应用临时文件，可能被活动进程使用"),
    ("/opt", "额外应用和第三方组件"),
    ("/boot", "内核和启动相关文件"),
    ("/etc", "系统配置"),
]])
para("硬件/系统：Ubuntu 24.04.4 LTS；Intel Core Ultra 9 285K，24核24线程；RAM 67,062,599,680字节（62.46 GiB，通常标称64GB）；RTX 4090 D，24,564 MiB 显存。硬件原始输出见 system_hardware.json，动态内存/显存占用仅代表采样时刻。")
para("系统根目录还存在 /swapfile_fingereye，分配空间64 GiB，但 /proc/swaps 显示它目前未启用；活动交换文件是 /swap.img，约8 GiB，采样时全部使用。前者占磁盘，后者同时用于虚拟内存；本轮没有删除系统swap文件或修改系统配置。/proc、/sys、/dev是内核/设备虚拟文件系统，du -x不会把它们算成SSD普通目录。")

section("5. 当前项目代码与目录各自做什么")
table(["位置", "内容/职责"], [
    ("BC/tools", "tight_project统一入口、任务合同、采集/训练/缓存/评估/审计调度"),
    ("BC/visuotactile", "DP与Transformer、采样器、历史输入、传感、训练和控制相关实现"),
    ("BC/isaacsimenvs、rl_games", "仿真任务/专家与必要RL运行依赖；当前工程包含它们不表示本轮在跑RL"),
    ("BC/configs", "运行合同、训练/评估配置、有限session与资源参数"),
    ("BC/tests", "生产路径、mask、规划相位、缓存/恢复和执行准入回归"),
    ("BC/scripts", "保留仍被引用的运行/诊断工具；退休脚本已按清单删除"),
    ("BC/research_docs", "研究结论、谱系、命令与轻量科学证据"),
    ("BC/outputs/visuotactile/run", "真实采集、原始RGBD/H5、数值反馈、权重、特征/nominal缓存、owner日志"),
    ("BC/outputs/diagnostics", "本轮与历史审计、清理账本、最小复现和统计报告"),
    ("BC/outputs/project_archive", "旧工作区归档和独有版本；有硬链接、符号链接，不是全新独立拷贝的简单总和"),
    ("small object/FingerEyeLab", "当前仿真入口、手/传感器/物体资产、训练与实验数据"),
    ("small object/FingerEyePolicy、FingerEyeRW", "离线策略模块与真机相关模块"),
    ("small object/ABC_hf、third_party", "对象数据与外部依赖；具体占用见格式/目录记录"),
    ("Dex/source、scripts、configs、资产目录", "当前可运行IsaacLab源码、任务、装配入口、配置、几何与物理资产"),
    ("Dex/deliverables、checkpoints", "目前保留最新交付与完整多阶段策略必需组件；已清历史生成产物"),
])

section("6. 文件格式里到底装了什么")
table(["格式", "实际内容", "能否按后缀一概视为无用"], [
    (".py / .sh", "Python模型/数据/仿真/调度代码与shell启动命令", "不能；已删除的只是有证据退休的脚本/快照"),
    (".json / .yaml / .yml / .toml / .ini", "配置、数据manifest、运行合同、来源/哈希、实验结论", "不能；JSON也可能是训练数据索引或运行输入"),
    (".jsonl / .jsonl.zst", "逐tick动作/反馈、规划、逐step训练、owner事件与压缩数值记录", "不能；存在被控制器作为reference输入的文件"),
    (".pt / .pth", "PyTorch模型、Adam/EMA/RNG恢复状态；也可能是DINO特征、numeric或DP nominal缓存", "不能等同于所有都是checkpoint"),
    (".h5 / .hdf5", "按episode组织的RGB、深度、有效mask、关节、力、相机时序、动作与真实反馈", "不能等同于普通历史数字或MP4"),
    (".npz / .npy / .csv", "压缩或原始数组、关节轨迹、传感/几何/曝光/误差表", "按数据来源与依赖判断"),
    (".pkl / .pickle", "序列化Python对象；small object中有大量抓取/传感录制与中间对象", "不能只凭扩展名认定为过时checkpoint"),
    (".parquet", "列式数据集分片；本机主要来自ABC_hf/tactile_mnist_abc_small", "属于对象/触觉数据，不是视频"),
    (".sqlite3", "数据集manifest、trial和处理状态等数据库", "可用于当前数据管理或历史审计，按具体路径判断"),
    (".ply", "几何网格/点云资产或重建数据", "不能按图片或普通视频删除"),
    (".usd / .usda / .usdc / .urdf / .obj / .stl / .dae", "仿真场景、机器人结构、物体几何、碰撞/质量/关节等资产", "当前任务资产保留"),
    (".mtl / .mdl / .png / .jpg / .exr", "材质、纹理、原始传感图、深度/可视化或报告图", "图片可能是训练输入，不按视频授权整体删除"),
    (".mp4 / .avi / .mkv / .mov / .webm", "普通编码视频文件", "两个项目本轮识别到并删除4,607个MP4；嵌入档案或H5的帧另属数据"),
    (".zst / .gz / .tar / .zip", "压缩数据、视觉缓存归档、源码/实验档案", "容器后缀本身不说明内部内容"),
    (".log / .txt / .md / .html", "执行日志、命令、说明、实验与本轮报告", "活动日志与可追溯证据可能仍需保留"),
    (".pyc / .pyo / __pycache__", "Python字节码缓存", "可重建；本轮清理旧副本，活动解释器可能重新生成"),
    (".so / .a / .bin / .safetensors", "原生库/二进制数据/模型张量，具体按位置判定", "不能按二进制文件全部删除"),
    (".git/objects/*.pack", "Git压缩版本历史，可能包含已从工作树删掉的源码或视频", "本轮未重写历史，删除工作树文件不保证Git对象同步缩小"),
    (".partial", "未最终命名或部分写入的产物，可能是恢复/缓存中间态", "BC尚有约5.226GiB，未证明无用且未直接删除"),
])
for root, data in formats.items():
    total = sum(x['allocated_bytes'] for x in data['filetypes'].values())
    count = sum(x['files'] for x in data['filetypes'].values())
    para(f"{root} 格式扫描：{tstamp(data['started_utc'])} 至 {tstamp(data['ended_utc'])}；{count:,} 个独立inode文件，共 {gib(total)} GiB；排除.git、不跟随符号链接、同一root内硬链接去重；扫描错误 {len(data['errors'])} 项。此口径不含目录块或.git，不能与du目录总量直接等同。")
    rows = sorted(data['filetypes'].items(), key=lambda x:-x[1]['allocated_bytes'])[:18]
    table(["格式", "文件数（inode去重）", "分配空间 GiB"], [(ext,f"{v['files']:,}",gib(v['allocated_bytes'])) for ext,v in rows])
    videos = {k:v['files'] for k,v in data['filetypes'].items() if k.lower() in {'.mp4','.avi','.mkv','.mov','.webm','.m4v'}}
    para("清理后普通视频后缀复核：" + (json.dumps(videos,ensure_ascii=False) if videos else "未发现上述普通视频格式文件。"))
para("已实际打开一个当前验证原轨H5核对，而非仅按后缀猜测：layout10_validation_28818000/demonstration/data.h5 中 rgb_u8 为 [257,3,3,252,448] uint8，depth_m 为 [257,3,1,252,448] float32，depth_valid 同形状 bool；actuator_target_rad 为 [257,29] float32，还含逐帧相机时间/外参、接触力、关节、prior_plan、真实transition反馈等。完整dataset名、shape和dtype见 format_h5_example.json。")
para("small object也已读取实际格式证据：recording_003.pkl 的opcode含 fingereye.xhand_auto_seed_pose.v1、机器人URDF、joint_names、current_joint_values、target_action；只检查序列化opcode，没有执行反序列化。Parquet样例含1,421行，字段为id、label、mesh.vertices与mesh.faces，实际是带标签网格数据。SQLite含objects/candidates/sources/trials等表。当前stage10的sensor_frames.zip含29,322个成员，样例为index_back_*.npy传感数组；不能把这个ZIP当成普通视频删除。")

section("7. 删除后验证与仍在进行的科研任务")
para("清理后45项相关生产回归全部通过（26.18秒，1个已存在的requests依赖版本警告）。git diff --check 通过。BC 1,605个保护文件的设备/inode/大小/mtime与清理前一致；Dex保护文件664个仍在；14项runtime文件与最新G2共15项SHA256匹配；286个生产Python文件SHA与本次实际训练配置记录完全一致。详细身份证据在 final_verification.json 和 final_protection_audit.json。")
para(f"原 Tight-Insertion 入口修复重训仍由已有owner执行，未被本轮清理停止、重启或改job。采样时 A 的 progress 为 epoch={progress['epoch']}、optimizer updates={progress['updates']}（{tstamp(progress['utc'])}），入口曝光summary逐项记录在 SUMMARY.json；后续B、配套缓存/Transformer和完整闭环需按原合同继续。清理完成不代表原科研三问已经全部得到实验结论。")
para("当前合同仍使用累计180条训练池、6条验证；本轮没有因为空间清理改变样本池、mask、规划/控制频率、网络或模型选择规则。旧终测记录没有被拿来重新调参。")
para("限制：普通用户不能读取部分系统、其他用户以及IsaacSim screenshots目录；du错误列表完整保留，不能把不可见目录估计成0。open-file扫描同样无法检查无权限进程，已跳过本用户可见仍被打开的两份Dex日志。上述保护与回归证明当前明确检查范围，未启动新的small object/Dex完整物理rollout来宣称任务成功率不变。")
para("删除后的可复跑边界：Git已跟踪源码可以按历史版本恢复；未纳入Git的旧数值、权重和视频已经删除，SHA只能核对身份，不能从哈希重建原文件。旧实验报告中的链接可能指向已删除产物；保留这些轻量报告是保留结论与删除账本，不是声称旧大产物仍可完整复跑。")

section("8. 实际命令、证据与复查入口")
para("所有命令均在 /home/CNS2025331827/docs/bc+rl_RSS 下执行；没有sudo、没有跨符号链接删除、没有git gc/历史改写。三类大产物删除通过不可变计划+SHA、逐文件身份复核、open-file排除与逐行账本执行。旧源码副本与死脚本另有逐文件清单。不要再次执行apply试图“复跑删除”，应读取现有账本复查。")
commands = [
    "df -B1 --output=source,fstype,size,used,avail,pcent,target / /boot/efi",
    "ionice -c3 du -x -B1 --max-depth=3 /",
    "python outputs/diagnostics/system_cleanup_20261121_01/cleanup.py plan videos",
    "python outputs/diagnostics/system_cleanup_20261121_01/cleanup.py apply videos --sha256 " + load('videos_result.json')['plan_sha256'],
    "python outputs/diagnostics/system_cleanup_20261121_01/cleanup.py apply old_dagger --sha256 " + load('old_dagger_result.json')['plan_sha256'],
    "python outputs/diagnostics/system_cleanup_20261121_01/cleanup.py apply dex --sha256 " + load('dex_result.json')['plan_sha256'],
    "OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 /home/CNS2025331827/miniconda3/envs/isaaclab/bin/python -m pytest -q tests/test_native_entry_sampling.py tests/test_tight_project.py tests/test_frozen_visual_io.py tests/test_fresh_rollouts.py tests/test_tight_night_frontend_handover.py",
    "git diff --check",
    "python outputs/diagnostics/system_cleanup_20261121_01/build_report.py",
]
text_parts.extend(commands)
html_parts.append("<pre>"+html.escape("\n".join(commands))+"</pre>")
evidence = [
    ('SUMMARY.json','本报告所有结构化统计与采样状态'),
    ('videos_result.json','视频删除结果'), ('videos_deleted.jsonl','逐视频删除账本'),
    ('old_dagger_result.json','旧DAgger删除结果'), ('old_dagger_deleted.jsonl','旧DAgger逐文件账本'),
    ('dex_result.json','四Dex目录删除与两份open日志跳过'), ('dex_deleted.jsonl','Dex逐文件账本'),
    ('dex_source_result.json','历史源码副本清理结果'), ('dex_source_deleted.jsonl.gz','588800份快照副本删除账本'),
    ('dex_source_plan.jsonl.gz','源码副本不可变计划'),
    ('dead_code_audit.json','退休脚本候选、保留引用闭包和限制'), ('dead_code_deleted.jsonl','232个脚本/配置的路径与SHA'),
    ('final_verification.json','最终保护身份、SHA、生产源码与git检查'),
    ('final_protection_audit.json','独立保护复核'),
    ('dex_known_runtime_protected.json','当前多阶段运行组件及SHA'), ('dex_protected.json','Dex664文件保护集合'),
    ('fingereye_dependency_audit.json','FingerEye当前依赖链、源码位置与命令'),
    ('filetypes_after.json','两个项目全部格式统计及最大文件样例'), ('format_h5_example.json','真实H5字段、shape、dtype'),
    ('format_other_examples.json','small object的pickle、Parquet、SQLite和传感ZIP样例'),
    ('system_after_du.tsv','系统可见三级目录分配量'), ('system_after_du_errors.log','权限/运行时扫描错误'),
    ('docs_after_du.tsv','项目目录初次清理后占用；Dex最终值由dex_after_du.tsv覆盖'),
    ('dex_after_du.tsv','四Dex目录最终占用'), ('system_hardware.json','硬件、磁盘、内存、GPU、swap原始输出'),
    ('dex_open_processes.json','仍打开旧日志的编译worker'), ('regression.log','45项回归完整输出'),
]
table(['证据文件','内容'],evidence)
html_parts.append("<p>可直接打开："+" · ".join("<a href='"+html.escape(name,quote=True)+"'>"+html.escape(name)+"</a>" for name,_ in evidence)+"</p>")
html_doc = "<!doctype html><html lang='zh-CN'><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'><title>系统空间与项目清理报告</title><style>body{max-width:1200px;margin:32px auto;padding:0 24px;font:16px/1.7 system-ui,sans-serif;color:#202a36;background:#f7f9fc}h2{margin-top:40px;font-size:22px;color:#1b405c;border-bottom:1px solid #dce3ea;padding-bottom:8px}table{border-collapse:collapse;width:100%;font-size:14px;background:white}th,td{padding:9px 12px;border:1px solid #dce3ea;text-align:left;vertical-align:top;overflow-wrap:anywhere}th{background:#edf2f8}p{overflow-wrap:anywhere}.scroll{overflow:auto}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#162532;color:#edf5fc;padding:20px;border-radius:6px;font-size:13px}.disk{display:flex;height:32px;border-radius:6px;overflow:hidden}.disk span{display:block}.muted{color:#667080;font-size:13px}a{color:#176a9d}</style>" + "\n".join(html_parts) + "</html>\n"
(BASE / 'REPORT.html').write_text(html_doc)
(BASE / 'REPORT.txt').write_text('\n\n'.join(text_parts)+'\n')
print(json.dumps({'report':str(BASE/'REPORT.html'),'available_GiB':after['available_to_user_bytes']/G,'confirmed_released_GiB':released/G,'deleted_files':summary['deleted_files']},ensure_ascii=False))
