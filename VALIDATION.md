# 多轨转写验证

2026-12-12 · Python 3.12 · Basic Pitch ONNX 0.4.0 · Demucs 5c90dfd2

**结论**　可用于听辨和声、建立可编辑的分轨草稿。声部数正确仍可能有漏音、串线和音色残留。真实流行歌曲、不同歌手和整曲变速场景还缺少足够的逐音真值。以下各组实验目的不同，不能直接合并为一个准确率。

## 真人无伴奏分轨

从 [Cantoría Dataset v1.0.0](https://zenodo.org/records/5878677) 取同一组四位歌手的四段录音，共 101 秒。按女高、女低、男高、男低的顺序编号 1–4。每首叠加四个单声部、六个二重唱、四个三重唱和一个四重唱，共 15 种非空组合。保留原始相对电平，仅对混合信号作统一增益。只把混合信号交给解码器，上限固定 4，灵敏度 0.5，不输入实际声部数或音高参考。

| 分组 | 曲目 | 近似起点 | 长度 |
| --- | --- | ---: | ---: |
| 开发 | HCB · Hoy comamos y bebamos | 1 s | 24 s |
| 开发 | YSM · Yo me soy la morenica | 2 s | 29 s |
| 留出 | VBP · Virgen Bendita sin par | 8 s | 24 s |
| 留出 | EJB2 · El Jubilate，第二部分 | 1 s | 24 s |

在 HCB、YSM 上调整算法后，固定默认参数评估 VBP、EJB2。按曲目留出，歌手相同。共享底层录音的组合之间有关联，60 组只来自四首曲目。

### 留出曲目

| 声部数 | 组合数 | 轨数相符 | 音高集合 F1 | 固定分轨 F1 | 逐帧音数相符 | SI-SDR 增益 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 8 | 8 | 80.9% | 80.9% | 90.6% | — |
| 2 | 12 | 11 | 79.9% | 79.1% | 77.0% | +5.80 dB |
| 3 | 8 | 8 | 77.0% | 73.8% | 60.3% | +5.27 dB |
| 4 | 2 | 2 | 73.4% | 65.4% | 40.1% | +4.70 dB |

留出组有 29/30 组轨数正确，音高集合和固定分轨的宏平均 F1 分别为 79.0% 和 77.3%。VBP 的男高与男低二重唱多拆出一轨。开发组为 30/30，两个 F1 分别为 73.9% 和 71.3%。原始统计见[留出组](reports/heldout.jsonl)和[开发组](reports/dev.jsonl)。

### 全部四首

| 声部数 | 组合数 | 轨数相符 | 音高集合 F1 | 固定分轨 F1 | 逐帧音数相符 | SI-SDR 增益 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 16 | 16 | 78.2% | 78.2% | 90.9% | — |
| 2 | 24 | 23 | 77.4% | 76.2% | 78.3% | +5.46 dB |
| 3 | 16 | 16 | 74.5% | 70.4% | 62.8% | +4.64 dB |
| 4 | 4 | 4 | 71.1% | 62.6% | 44.3% | +4.04 dB |

- **轨数相符**按整段输出非空轨道的条数统计。逐帧音数只比较每帧不同音高的数量，包含休止帧。四重唱全都输出四轨，逐帧音数却仅有 44.3% 相符。
- **音高集合 F1** 每 10 ms 比较最近整数 MIDI 半音是否相同，同度合并。参考为数据集提供的独立声轨 pYIN 结果，取最近时间帧，存在估计误差。该指标不考核起音和时值的逐音匹配。
- **固定分轨 F1** 为整段选择一次最佳一对一配对，统计同一帧内同一轨的正确音高。中途交换声部、漏轨和多余轨会扣分。各组合等权平均，按一位小数显示。
- **SI-SDR 增益** 比较分离 WAV 与直接使用混合音的差异，单位为 dB。按整段最优一对一配对，缺轨用混合音补，额外轨不计入此音频指标。正值代表目标声部相对干扰更突出，仍可能串音。

## 安静的和声能否听出来

对留出两首各取女高与女低、男高与男低两对。按整段 RMS 归一后调低第二声部。每档共 6,599 个两者同时演唱且半音不同的帧。下表的命中按帧合并计数，允许出现在任一轨，也允许存在其他音，需结合轨数看。两个灵敏度单独跑，不逐例选优。

| 第二声部电平 | 默认 0.5 命中第二音 | 默认 0.5 两音全中 | 提高至 0.8 两音全中 | 两轨输出组数，0.5 / 0.8 |
| --- | ---: | ---: | ---: | ---: |
| 0 dB | 82.7% | 70.2% | 71.7% | 3 / 2 |
| −6 dB | 77.0% | 67.2% | 70.9% | 3 / 3 |
| −12 dB | 53.8% | 48.1% | 60.2% | 4 / 4 |
| −18 dB | 11.4% | 10.1% | 26.9% | 2 / 4 |

即便 −18 dB 时高灵敏度能让四组都输出两轨，仍有七成以上的重叠帧未能同时找准两个音。建议对弱和声另导出高灵敏度版本再独奏对比。详见[默认值](reports/quiet.jsonl)和[高灵敏度](reports/quiet-sensitive.jsonl)。

## 加入伴奏

每首都用完整四声部。电子打击乐按相同 RMS 加入，另取数据集的真实管风琴伴奏混音，按波形相关性对齐。两种混音均先用 CPU 运行 Demucs，再以相同参数转写分出的人声。无伴奏行直接转写。表中每行四段，全部输出四轨。

| 输入 | 音高集合 F1 | 固定分轨 F1 | 逐帧音数相符 |
| --- | ---: | ---: | ---: |
| 清唱 | 71.1% | 62.6% | 44.3% |
| [清唱加电子打击乐](reports/backing.jsonl) | 70.2% | 59.3% | 42.4% |
| [原始管风琴伴奏混音](reports/organ.jsonl) | 66.2% | 55.3% | 40.3% |

## 其他歌曲与器乐

**九段编曲导出检查**　[逐轨统计](reports/mixed.json)含 Science 38 秒、Mystery 44 秒、マジック・メイド 46 秒、另一段流行音乐 46 秒及同一系列五段练习曲各 32 秒。前两首复用已有分离音轨，另七段重新从混音分离。九段均通过 MIDI 回读，前三段分别估计为 188、173、176 BPM，各输出三条人声线。流行音乐片段未输出人声。没有人声真值，无法据此确认实际和声数或排除乐器误判。未上传本地音源。

**五份匿名 MIDI 还原检查**　[结果](reports/instruments.json)取每首 15–35 秒内的起音，分别用 TimGM6mb 渲染贝斯和鼓，重新估速并转写。按音高或 GM 鼓号一致、起音偏差不超过 50 ms 一对一匹配，跨五首合并计数。贝斯命中 130/349，预测 439，F1 33.0%。鼓命中 251/1191，预测 606，F1 27.9%。归并相近底鼓、军鼓、踩镲及部分镲片音色后命中 527，F1 58.7%。速度在 2% 以内的有四首，另一首将 85 估为 170。贝斯有整段八度错位和攻击段音高误判，鼓有漏击。这些是隔离音色实验，在完整混音中还会受分离误差影响。

## 复现步骤

按 [README](README.md) 安装混音依赖。在仓库根目录执行以下命令。数据准备脚本使用 curl 按范围下载，检查 ZIP 索引及条目 CRC 后缓存到仓库外。若已有原始 ZIP，可在第一条命令加 `--archive /path/to/CantoriaDataset_v1.0.0.zip`。

```sh
python bench/prepare_cantoria.py ../cantoria --organ
python -m bench.evaluate ../cantoria/hcb ../cantoria/ysm --subsets all > dev.jsonl
python -m bench.evaluate ../cantoria/vbp ../cantoria/ejb2 --subsets all > heldout.jsonl
python -m bench.summarize heldout.jsonl
python -m bench.summarize dev.jsonl heldout.jsonl
python -m bench.with_backing ../cantoria/hcb ../cantoria/ysm ../cantoria/vbp ../cantoria/ejb2
python -m bench.with_backing ../cantoria/ysm ../cantoria/hcb ../cantoria/vbp ../cantoria/ejb2 --backing organ
python -m bench.quiet ../cantoria/vbp ../cantoria/ejb2
python -m bench.quiet ../cantoria/vbp ../cantoria/ejb2 --sensitivity 0.8
```

本地歌曲与五份 MIDI 均未附带。可用自己的恒速 GM MIDI 复测器乐，需装 `pretty_midi` 和 `tinysoundfont`，部分平台需要 PortAudio。执行 `python -m bench.instruments song1.mid song2.mid`。设备、浮点误差及依赖版本可能影响临界音符。

**数据致谢**　Helena Cuesta 与 Emilia Gómez，[Cantoría Dataset v1.0.0](https://doi.org/10.5281/zenodo.5878677)，[CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)。仅本地截取、叠加、对齐并评估。相关研究为 Helena Cuesta (2022)，[Data-driven Pitch Content Description of Choral Singing Recordings](https://zenodo.org/records/6389642)，Universitat Pompeu Fabra 博士论文。
