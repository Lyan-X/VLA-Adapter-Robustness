/* Original project interactions. No network calls or third-party runtime. */
(() => {
  "use strict";
  const data = window.VLA_DATA;
  if (!data) return;

  const zh = {
    skip: "跳至正文", navOverview: "概览", navResults: "结果", navReproduce: "复现",
    question: "标准环境下领先的策略，遇到扰动后还能保持领先吗？",
    subtitle: "独立复现研究 · LIBERO 仿真", code: "代码", results: "结果", reproduce: "复现",
    teaserKicker: "交互结果", teaserS1: "相同策略，不同排名", teaserS0: "C1 在两组评测中均领先",
    verdictS1: "排名发生反转。", verdictS0: "C1 在两组评测中均领先。",
    explainS1: "C2 在 Spatial 领先 C1 1.75 个百分点。C1 在 Plus 子集领先 C2 13.33 个百分点。",
    explainS0: "C1 在 Spatial 领先 C2 21.00 个百分点，在 Plus 子集领先 14.33 个百分点。",
    chartNote: "成功率 · 10k 步。图中连线用于对照同一策略的汇总值。选择数据点可查看成功数。",
    chartNoteS0: "成功率 · 10k 步。连线用于对照汇总值。S0 的 C2 在 Plus 为 68.67%，位于 70% 刻度下方。",
    chartLimit: "排名反转仅见于 S1。这里比较的是 C1 与 C2 的完整训练配方。裁剪和随机流差异限制了因果归因。",
    summaryS0: "S0 · C1 在两组评测中领先 C2", summaryS1: "S1 · C1 与 C2 排名反转",
    episodes400: "每个策略 400 局", episodes300: "每个策略 300 局",
    abstractKicker: "01 / 研究", abstractTitle: "摘要",
    abstractText: "在标准仿真中领先的策略，可能在视觉条件变化后失去优势。我们在 LIBERO 上复现 VLA-Adapter，并比较四种双相机微调配方。两个续训种子共享 3,000 步起始检查点，各续训 7,000 步。我们在 Spatial-Final 和固定的 LIBERO-Plus Spatial 扰动子集上评测。观察到的排名随续训种子和评测集变化。这些仿真结果尚不能回答完整 LIBERO-Plus 或真实机器人上的表现。",
    methodKicker: "04 / 方法", cameraTitle: "两路相机共享什么？",
    cameraIntro: "训练配方改变固定相机和腕部相机采样光度增强的方式。选择配方，查看增强开关和颜色参数。",
    augmentationTitle: "相机增强", fixedCamera: "固定相机", wristCamera: "腕部相机",
    augC0Title: "上游标准流程", augC1Title: "共享开关 · 共享颜色", augGTitle: "共享开关 · 独立颜色",
    augC2Title: "独立开关 · 独立颜色",
    augC0: "C0 保留上游增强与裁剪流程，示意图不模拟上游采样。",
    augC1: "两路视角使用同一个采样开关和颜色参数。",
    augG: "两路共享增强开关，分别采样颜色参数。",
    augC2: "两路分别采样增强开关和颜色参数，独立采样也可能得到相同结果。",
    gateLabel: "开关", colorLabel: "颜色",
    recipeReference: "C0 使用上游变换。C1 共享开关和颜色参数。G 共享开关并分别采样颜色。C2 独立采样两者。显式增强开关概率为 0.8。亮度和对比度范围为 0.8–1.2，饱和度为 0.85–1.15，色相为 −0.03–0.03。",
    resample: "重新采样示意", conceptNote: "概念示意 · 非仿真采样。独立采样可能相同。图中展示采样关系的示例。",
    cropNote: "显式配方先裁剪，再进行颜色调整。C0 保留上游变换。审计发现部分分支的裁剪和恢复后的随机流存在差异，限制了对单一机制的归因。每路相机每次输入使用一帧。",
    augmentationSource: "阅读增强审计", architectureKicker: "模型接口",
    architectureTitle: "从观测到动作", architectureIntro: "查看已审计的 Spatial-Pro 配置中的接口。",
    inputModule: "输入", actionModule: "动作头", inputShape: "RGB · 文本 · 状态",
    bridgeModule: "桥接注意力", bridgeShape: "64 个查询",
    moduleInput: "两路 256 × 256 RGB 图像预处理为 224 × 224，再与任务指令进入视觉语言模型。8 维机器人状态单独投影到动作头。",
    moduleVlm: "DINO 和 SigLIP 视觉特征投影到 Qwen 的 896 维隐藏空间。两路图像形成 512 个视觉位置。24 层语言模型返回含嵌入输出的 25 组隐藏状态，形状随批次和文本长度变化。",
    moduleBridge: "动作头使用 64 个动作查询。每个 Pro 残差块对自注意力、任务和适配器的键值分别投影，适配器包含动作表示和投影后的本体状态。任务分数经 tanh 门控后，与其他分数一起执行 softmax。",
    moduleAction: "最终线性层为每个块位置输出 7 个连续值，形成 8 × 7 动作块。评测循环使用数据集统计反归一化，并按官方流程处理夹爪和 FIFO 执行。",
    moduleSource: "查看源码与结构说明", resultsKicker: "05 / 证据", resultsTitle: "结果与不确定性",
    resultsIntro: "以下为续训至 10k 步后在固定 Final 清单上的结果。Spatial-Final 每个策略 400 局。Plus-Final 为 Spatial 扰动子集，共 300 局。",
    tableCaption: "按续训种子和配方统计的 Final 结果", seed: "种子", recipe: "配方",
    notEvaluated: "未评测", uncertaintyTitle: "Plus-Final 上的 C1 − C0",
    uncertaintyIntro: "逐局配对自助法和任务簇自助法反映不同层面的不确定性。两个任务簇区间都跨越零。",
    episodeInterval: "逐局配对 95% 区间", clusterInterval: "任务簇 95% 区间",
    intervalTableCaption: "差值和区间，单位为百分点", difference: "差值",
    episodeShort: "逐局区间", clusterShort: "任务簇区间",
    scopeNote: "发布版本包含 9,600 条历史逐局记录和 53 项统计比较。两个种子共享 3k 起始检查点，固定清单存在历史接触。方向一致不足以证明跨独立训练的稳定性。C1 − C0 比较的是完整配方。",
    ratesSource: "成功率表", effectsSource: "配对比较", protocolSource: "评测协议", provenanceSource: "数据溯源",
    reproduceKicker: "08 / 复现", reproduceTitle: "复算统计结果",
    reproduceIntro: "从 v1.0.1 仓库开始，在独立环境安装分析依赖并校验发布文件。最后两条命令检查逐局记录与参考比较及运行测试。",
    expectedOutput: "预期校验包含 9,600 条逐局记录和 53 项比较。发布记录可用于 CPU 统计复算。模型推理和训练需要另行取得权重、数据、资产及上游环境。",
    reproSource: "完整复现指南", citationKicker: "09 / 引用", citationTitle: "引用",
    copyCitation: "复制引用", citationIntro: "请引用发布的软件，以及工作中使用的上游模型和基准论文。",
    templateSource: "固定版本的模板源码", licenses: "许可与署名",
    credits: "网站模板改编自 <a href=\"https://nerfies.github.io/\">Nerfies</a>，原作者为 Keunhong Park 等。布局和交互为本研究调整。改编模板采用 <a href=\"https://creativecommons.org/licenses/by-sa/4.0/\">CC BY-SA 4.0</a> 许可。"
  };
  const enExtra = {
    gateLabel: "Gate", colorLabel: "Color",
    moduleInput: "Two 256 × 256 RGB views are preprocessed to 224 × 224 and enter the vision-language model with the instruction. The 8-dimensional robot state is projected separately for the action head.",
    teaserS0: "C1 leads on both sets", verdictS0: "C1 leads on both sets.",
    explainS0: "C1 leads C2 by 21.00 points on Spatial and 14.33 points on the Plus subset.",
    chartNoteS0: "Success rate · 10k updates. Lines compare summary values. S0 C2 on Plus is 68.67%, below the 70% tick.",
    augC0Title: "Upstream transform", augC1Title: "Shared gate · shared color",
    augGTitle: "Shared gate · independent color", augC2Title: "Independent gates · independent color",
    augC0: "C0 retains the upstream augmentation and crop. This schematic does not simulate its sampling.",
    augC1: "Both views use the same sampled gate and color parameters.",
    augG: "Both views share the gate and draw color parameters independently.",
    augC2: "Each view draws its gate and color parameters independently. Independent draws can coincide.",
    moduleVlm: "DINO and SigLIP features project to Qwen's 896-dimensional hidden width. The two views yield 512 visual positions. The 24 language layers return 25 hidden states including embeddings. Shapes depend on batch and prompt length.",
    moduleBridge: "The action head uses 64 action queries. Each Pro residual block projects self, task and adapter keys and values separately. The adapter includes action representations and projected proprioception. Task scores pass through a tanh gate before joint softmax.",
    moduleAction: "The final linear layer outputs seven continuous values per chunk position, forming an 8 × 7 action chunk. The evaluation loop unnormalizes with dataset statistics, processes the gripper and executes the FIFO queue."
  };
  const en = {...enExtra};
  document.querySelectorAll("[data-i18n]").forEach(el => {
    if (!(el.dataset.i18n in en)) en[el.dataset.i18n] = el.textContent;
  });
  document.querySelectorAll("[data-i18n-html]").forEach(el => {
    en[el.dataset.i18nHtml] = el.innerHTML;
  });
  let lang = "en", seed = "S1", aug = "C1", module = "input";
  let point = {branch: "C1", split: "Plus-Final"};
  const byId = id => document.getElementById(id);
  const tr = key => (lang === "zh" ? zh[key] : en[key]) || en[key] || key;
  const fmt = n => Number(n).toFixed(2);
  const rowFor = branch => data.rows.find(r => r.seed === seed && r.branch === branch);
  const setKey = (el, key) => { el.dataset.i18n = key; el.textContent = tr(key); };
  const press = (attribute, value) => {
    document.querySelectorAll("[" + attribute + "]").forEach(el => {
      el.setAttribute("aria-pressed", String(el.getAttribute(attribute) === value));
    });
  };
  function translate() {
    document.documentElement.lang = lang === "zh" ? "zh-Hans" : "en";
    document.querySelectorAll("[data-i18n]").forEach(el => { el.textContent = tr(el.dataset.i18n); });
    document.querySelectorAll("[data-i18n-html]").forEach(el => { el.innerHTML = tr(el.dataset.i18nHtml); });
    press("data-lang", lang);
    showPoint();
    showSample();
  }
  function setLanguage(value) {
    const sections = Array.from(document.querySelectorAll("main section[id]"));
    const linked = location.hash && byId(location.hash.slice(1));
    const linkedRect = linked && linked.getBoundingClientRect();
    const visibleLink = linkedRect && linkedRect.top < window.innerHeight * .8 && linkedRect.bottom > 85;
    const section = visibleLink ? linked :
      sections.filter(el => el.getBoundingClientRect().top <= 85).pop() || sections[0];
    const before = section.getBoundingClientRect().top;
    const root = document.documentElement;
    const previous = root.style.scrollBehavior, previousAnchor = root.style.overflowAnchor;
    root.style.scrollBehavior = "auto";
    root.style.overflowAnchor = "none";
    lang = value;
    translate();
    const after = section.getBoundingClientRect().top;
    window.scrollBy(0, after - before);
    root.style.scrollBehavior = previous;
    root.style.overflowAnchor = previousAnchor;
  }
  function showPoint() {
    const row = rowFor(point.branch);
    const count = row && row[point.split === "Spatial-Final" ? "spatial" : "plus"];
    if (!count) return;
    const suffix = lang === "zh" ? " 成功" : "";
    byId("point-detail").textContent = point.branch + " · " + point.split + " — " +
      count.successes + "/" + count.n + " (" + fmt(100 * count.successes / count.n) + "%)" + suffix;
  }
  function setSeed(value) {
    seed = value;
    press("data-seed", value);
    document.querySelectorAll("[data-seed-panel]").forEach(el => { el.hidden = el.dataset.seedPanel !== value; });
    const suffix = value === "S1" ? "S1" : "S0";
    setKey(byId("teaser-title"), "teaser" + suffix);
    setKey(byId("teaser-verdict"), "verdict" + suffix);
    setKey(byId("teaser-explanation"), "explain" + suffix);
    setKey(document.querySelector(".teaser-panel .figure-note"), value === "S1" ? "chartNote" : "chartNoteS0");
    point = {branch: "C1", split: "Plus-Final"};
    showPoint();
  }
  function selectPoint(el) {
    const parts = el.dataset.point.split("|");
    point = {branch: parts[0], split: parts[1]};
    showPoint();
  }
  const specs = {
    C0: {title: "augC0Title", desc: "augC0"},
    C1: {title: "augC1Title", desc: "augC1"},
    G: {title: "augGTitle", desc: "augG"},
    C2: {title: "augC2Title", desc: "augC2"}
  };
  let sample = [];
  function colorDraw() {
    return {b: .8 + Math.random() * .4, c: .8 + Math.random() * .4,
      s: .85 + Math.random() * .3, h: -.03 + Math.random() * .06};
  }
  function drawSample(initial) {
    if (aug === "C0") { sample = []; return; }
    const firstGate = initial ? true : Math.random() < .8;
    const secondGate = aug === "C2" ? (initial ? false : Math.random() < .8) : firstGate;
    const firstColor = initial ? {b: 1.08, c: .95, s: 1.07, h: .01} : colorDraw();
    const secondColor = aug === "C1" ? firstColor : colorDraw();
    sample = [{gate: firstGate, color: firstColor}, {gate: secondGate, color: secondColor}];
  }
  function showSample() {
    const labels = [byId("fixed-label"), byId("wrist-label")];
    const scenes = Array.from(document.querySelectorAll(".camera-scene"));
    labels.forEach((el, i) => {
      if (aug === "C0") {
        el.textContent = lang === "zh" ? "上游流程" : "Upstream transform";
        scenes[i].style.filter = "";
        return;
      }
      const gate = aug === "C2" && i === 1 ? "g2" : "g1";
      const color = aug === "C1" || i === 0 ? "θ1" : "θ2";
      el.textContent = (lang === "zh" ? "开关 " : "Gate ") + gate + " · " +
        (lang === "zh" ? "颜色 " : "Color ") + color;
      const s = sample[i], c = s.color;
      scenes[i].style.filter = s.gate ? "brightness(" + c.b + ") contrast(" + c.c +
        ") saturate(" + c.s + ") hue-rotate(" + (c.h * 360) + "deg)" : "";
    });
    let message;
    if (aug === "C0") {
      message = lang === "zh" ? "示意图保留原始外观。" : "The schematic keeps its original appearance.";
    } else {
      const state = s => s.gate ? (lang === "zh" ? "增强，亮度 " : "augmented, brightness ") + fmt(s.color.b)
        : (lang === "zh" ? "未增强" : "not augmented");
      message = (lang === "zh" ? "示意采样 · 固定：" : "Illustrative sample · Fixed: ") + state(sample[0]) +
        (lang === "zh" ? "；腕部：" : "; wrist: ") + state(sample[1]) + ".";
    }
    byId("sample-description").textContent = message;
    byId("resample").disabled = aug === "C0";
  }
  function setAug(value) {
    aug = value;
    press("data-aug", value);
    setKey(byId("aug-title"), specs[value].title);
    setKey(byId("aug-description"), specs[value].desc);
    drawSample(true);
    showSample();
    updateSharing();
  }
  function updateSharing() {
    byId("sharing-map").hidden = aug === "C0";
    if (aug === "C0") return;
    const sharedGate = aug !== "C2", sharedColor = aug === "C1";
    byId("gate-wrist").textContent = sharedGate ? "g1" : "g2";
    byId("color-wrist").textContent = sharedColor ? "θ1" : "θ2";
    byId("gate-connection").dataset.shared = String(sharedGate);
    byId("color-connection").dataset.shared = String(sharedColor);
  }
  const upstream = "https://github.com/OpenHelix-Team/VLA-Adapter/blob/23fa0c9c159e2aa04341cdd3e924f44061311060/";
  const modules = {
    input: ["moduleInput", "https://github.com/Lyan-X/VLA-Adapter-Robustness/blob/v1.0.1/docs/architecture.md"],
    vlm: ["moduleVlm", upstream + "prismatic/extern/hf/modeling_prismatic.py"],
    bridge: ["moduleBridge", upstream + "prismatic/models/action_heads.py"],
    action: ["moduleAction", "https://github.com/Lyan-X/VLA-Adapter-Robustness/blob/v1.0.1/docs/evaluation.md"]
  };
  function setModule(value) {
    module = value;
    press("data-module", value);
    setKey(byId("module-description"), modules[value][0]);
    byId("module-source").href = modules[value][1];
  }
  async function copyCitation() {
    const text = byId("citation-text").textContent;
    let copied = false;
    try {
      if (navigator.clipboard && navigator.clipboard.writeText) {
        await navigator.clipboard.writeText(text);
        copied = true;
      }
    } catch (_) { /* Try the local selection fallback. */ }
    if (!copied) {
      const field = document.createElement("textarea");
      field.value = text;
      field.style.cssText = "position:fixed;top:0;left:-9999px";
      document.body.appendChild(field);
      field.select();
      try { copied = document.execCommand("copy"); } catch (_) { copied = false; }
      field.remove();
      byId("copy-citation").focus({preventScroll: true});
    }
    byId("copy-status").textContent = copied
      ? (lang === "zh" ? "引用已复制。" : "Citation copied.")
      : (lang === "zh" ? "请选中引用文本复制。" : "Select the citation text to copy.");
  }
  const handlers = {"data-lang": setLanguage, "data-seed": setSeed, "data-aug": setAug, "data-module": setModule};
  Object.keys(handlers).forEach(attribute => {
    const buttons = Array.from(document.querySelectorAll("[" + attribute + "]"));
    buttons.forEach((button, index) => {
      button.addEventListener("click", () => handlers[attribute](button.getAttribute(attribute)));
      button.addEventListener("keydown", e => {
        let target = index;
        if (e.key === "ArrowRight" || e.key === "ArrowDown") target = (index + 1) % buttons.length;
        else if (e.key === "ArrowLeft" || e.key === "ArrowUp") target = (index + buttons.length - 1) % buttons.length;
        else if (e.key === "Home") target = 0;
        else if (e.key === "End") target = buttons.length - 1;
        else return;
        e.preventDefault();
        buttons[target].focus();
        handlers[attribute](buttons[target].getAttribute(attribute));
      });
    });
  });
  document.querySelectorAll("[data-point]").forEach(el => {
    ["click", "focus", "mouseenter"].forEach(event => el.addEventListener(event, () => selectPoint(el)));
    el.addEventListener("keydown", e => {
      if (e.key === "Enter" || e.key === " ") { e.preventDefault(); selectPoint(el); }
    });
  });
  byId("resample").addEventListener("click", () => { drawSample(false); showSample(); });
  byId("copy-citation").addEventListener("click", copyCitation);
  drawSample(true);
  showSample();
})();
