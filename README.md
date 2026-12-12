# Polytrack MIDI

把歌曲或 MV 的音轨转成可在 DAW 里编辑的多轨 MIDI。人声有和声时，程序会尝试拆成几条独立的单音旋律线，为每条线输出 MIDI 和 WAV。用离线试听页可以单听一条和声、循环难听清的段落、对照原曲与合成音。

**适用场景**是扒谱和学习编曲。四首真人合唱的 60 种组合中，整段轨数有 59 组相符，四声部的固定分轨 F1 为 62.6%。同度叠唱、交叉声部和小音量和声仍然困难。详见[验证记录](VALIDATION.md)，包括弱和声、带伴奏测试和失败样例。

## 开始使用

在仓库根目录执行。推荐 Python 3.12，处理 MP4、M4A 等输入需要能从命令行运行 FFmpeg。

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install '.[mix]'
polytrack song.mp4 --start 28 --duration 38 --player -o outputs/chorus
```

打开 `outputs/chorus/listen.html`。点 **S** 独奏，可同时选中多轨。点 **用分离音** 听分出的录音，点 **用 MIDI** 对照识别的音符。建议先听两条人声，再加贝斯和鼓。处理整曲时去掉 `--start` 和 `--duration`，换一个新的输出目录。程序会拒绝覆盖已有目录。

已有清唱或独立乐器轨时，安装 `python -m pip install .` 即可，任选一种输入方式。

```sh
polytrack quartet.wav --vocals-only --player -o outputs/choir
polytrack stems/ --stems --bpm 188 --beat 0.27 -o outputs/band
```

`--stems` 读取起点对齐的 `vocals`、`piano`、`bass`、`drums`、`guitar`、`other`，扩展名用小写 `.wav` 或 `.flac`，缺失的声部会跳过。已有一条混合人声时保留为 `vocals.wav`，程序会再拆和声。

| 选项 | 用法 |
| --- | --- |
| `--voices 4` | 人声轨数上限。默认 4，可选 1 到 6，真人定量验证覆盖 1 到 4。独唱可设 1。 |
| `--sensitivity 0.5` | 和声灵敏度，范围 0 到 1。弱和声可另跑 0.8 对照，若出现多余音符则调低。 |
| `--start`、`--duration` | 截取起点和长度，均以秒计。 |
| `--bpm`、`--beat` | 指定恒定速度与截取片段内任一拍的秒数。手填 BPM 时拍点默认在 0 秒。 |
| `--device cpu` | 混音分离可指定 cpu、cuda 或 mps。默认自动选择。 |
| `--player`、`--midi-only` | 前者额外生成试听页，后者省略 WAV 和试听页。 |

## 输出与对齐

- `arrangement.mid` 是带速度轨的 Type 1 MIDI，960 PPQ。各声部的 Type 0 文件放在 `parts/`。鼓用 GM 第 10 通道。
- `audio/` 中是 44.1 kHz、24 位双声道 WAV。人声按旋律线拆开。钢琴和鼓各保留整组音频，MIDI 进一步拆为钢琴高低音区、底鼓、军鼓、踩镲和镲片。播放器中只有对应独立 WAV 的行能切换分离音。
- `notes.csv` 记录音高、力度、相对截取起点的秒数和 MIDI tick。`summary.json` 记录原曲截取位置、速度来源、拍点、补白、轨数和音符数。
- 导入 DAW 时，把 MIDI 和 WAV 都放在工程起点。两者已加相同的前置补白 `audio_lead_in_s`，MIDI 内有 `Source start` 标记。试听页从截取片段的第 0 秒开始。程序只估计恒速拍点，写入 4/4，未推断小节强拍。纯人声缺少节拍依据时使用 120 BPM 网格，保留原始秒数。

## 工作方式与边界

1. 混音先经 [Demucs](https://github.com/adefossez/demucs) 六轨分离。已有分轨或清唱时跳过此步。
2. 人声结合 [Basic Pitch](https://github.com/spotify/basic-pitch) 的帧级音高与局部泛音强度，依次寻找可含休止的旋律线，压低已被解释的泛音，再根据音区和相邻音跳进重新分配音符。声部编号倾向于从高到低，第一轨可能是高和声。程序不跟踪歌手身份。
3. 每条人声 WAV 从估计音高引导的时频掩膜得到。未解释的声音主要留在第一轨，各轨可能串音。钢琴以 MIDI 60 为界分区。贝斯、鼓件和乐器类别都需要复核，尤其是八度、鼓的音色和快速起音。
4. 导出后重新读取总谱，检查轨数、时长、音符、力度和同键重叠。此步骤检查文件完整性，音乐准确度另行评估。

首次推理按需下载并校验模型的 SHA-256，缓存目录默认为 `~/.cache/polytrack`，可设置 `POLYTRACK_MODELS`。缓存就绪后设置 `POLYTRACK_OFFLINE=1` 可禁止下载。试听默认支持内置合成器，能加载 `tinysoundfont` 与 `pretty_midi` 中的 TimGM6mb 时会使用该音色库。

所有音频在本机处理。**生成的 listen.html 内含原曲录音**，分享时请留意授权。仓库仅包含代码、测试、空白播放器模板和统计结果，无歌曲、乐谱、数据集或模型权重。

## 验证

```sh
POLYTRACK_OFFLINE=1 python -m unittest discover -s tests -v
POLYTRACK_TEST_MODEL=1 python -m unittest discover -s tests -v
python -m bench.summarize reports/heldout.jsonl
```

第一条跳过需模型的集成测试，第二条会运行合成一至四声部的真实推理。更多命令见[复现步骤](VALIDATION.md#复现步骤)。
