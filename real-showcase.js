/* Pair videos by their recorded simulation step, holding the shorter rollout. */
(() => {
  'use strict';
  const pairs = window.VLA_REAL && window.VLA_REAL.pairs;
  if (!pairs || !pairs.length) return;
  const $ = id => document.getElementById(id);
  const tr = (en, zh) => document.documentElement.lang.startsWith('zh') ? zh : en;
  const videos = [$('real-left'), $('real-right')];
  const failureLabels = [];
  let selected = pairs[0], step = 0, speed = 1, playing = false, clock = 0, origin = 0, generation = 0, raf = 0;
  const end = () => Math.max(...selected.views.map(v => v.frames)) - 1;
  const outcome = value => value ? tr('Success', '成功') : tr('Failure', '失败');
  function labels() {
    $('real-pair-description').textContent = tr(selected.en, selected.zh);
    selected.views.forEach((v, i) => {
      const side = i ? 'right' : 'left';
      $('real-' + side + '-label').textContent = tr(v.label, v.label_zh || v.label) + ' · ' + outcome(v.success);
      $('real-' + side + '-status').textContent = step >= v.frames
        ? tr('Ended · final frame held', '已结束 · 保留末帧')
        : tr('Recorded step ', '记录步 ') + Math.min(Math.floor(step), v.frames - 1);
    });
    $('real-step').textContent = String(Math.floor(step)) + ' / ' + end();
    $('real-seek').value = String(Math.floor(step));
    $('real-provenance').textContent = tr(selected.provenance, selected.provenance_zh || selected.provenance);
    document.querySelectorAll('[data-real-case]').forEach(b => {
      const pair = pairs.find(p => p.id === b.dataset.realCase);
      b.textContent = tr(pair.en, pair.zh);
      b.setAttribute('aria-pressed', String(b.dataset.realCase === selected.id));
    });
  }
  function sync() {
    videos.forEach((v, i) => {
      if (v.readyState < 1 || !Number.isFinite(v.duration)) return;
      const last = selected.views[i].frames - 1;
      const target = Math.max(0, Math.min(step, last) / 5);
      const safe = Math.min(target, Math.max(0, v.duration - .025));
      if (Math.abs(v.currentTime - safe) > .075 || !playing) {
        try { v.currentTime = safe; } catch (_) {}
      }
      if (step >= last && playing) v.pause();
    });
    labels();
  }
  function pause() {
    playing = false;
    cancelAnimationFrame(raf);
    videos.forEach(v => v.pause());
  }
  function choose(pair) {
    pause(); generation++; selected = pair; step = 0;
    videos.forEach((v, i) => {
      v.removeAttribute('src'); v.load();
      v.poster = pair.views[i].poster;
      v.playbackRate = speed;
    });
    $('real-seek').max = String(end());
    $('real-error').textContent = '';
    labels();
  }
  function load() {
    const current = generation;
    return Promise.all(videos.map((v, i) => new Promise((resolve, reject) => {
      if (v.readyState >= 1) { resolve(); return; }
      const ok = () => { cleanup(); resolve(); };
      const bad = () => { cleanup(); reject(Error('video')); };
      const timer = setTimeout(bad, 15000);
      function cleanup() {
        clearTimeout(timer); v.removeEventListener('loadedmetadata', ok); v.removeEventListener('error', bad);
      }
      v.addEventListener('loadedmetadata', ok); v.addEventListener('error', bad);
      v.src = selected.views[i].src; v.load();
    }))).then(() => { if (current !== generation) throw Error('selection'); });
  }
  function tick(now) {
    if (!playing) return;
    step = Math.min(end(), origin + (now - clock) * speed / 1000 * 5);
    sync();
    if (step >= end()) { pause(); return; }
    raf = requestAnimationFrame(tick);
  }
  async function play(reset = false) {
    if (reset || step >= end()) step = 0;
    try {
      await load(); sync();
      videos.forEach((v, i) => {
        v.playbackRate = speed;
        if (step < selected.views[i].frames - 1) v.play().catch(() => {});
      });
      origin = step; clock = performance.now(); playing = true;
      $('real-error').textContent = '';
      cancelAnimationFrame(raf); raf = requestAnimationFrame(tick);
    } catch (_) {
      pause(); $('real-error').textContent = tr('Video could not be loaded. Retry playback.', '视频加载失败，请重试播放。');
    }
  }
  pairs.forEach(pair => {
    const button = document.createElement('button');
    button.type = 'button'; button.dataset.realCase = pair.id;
    button.textContent = tr(pair.en, pair.zh);
    button.addEventListener('click', () => choose(pair));
    $('real-case-picker').append(button);
  });
  document.querySelectorAll('[data-jump-case]').forEach(button => button.addEventListener('click', () => {
    const pair = pairs.find(p => p.id === button.dataset.jumpCase);
    if (!pair) return;
    choose(pair);
    $('actual-comparison').scrollIntoView({behavior: window.matchMedia('(prefers-reduced-motion: reduce)').matches ? 'auto' : 'smooth'});
  }));
  const seenFailures = new Set();
  pairs.forEach(pair => pair.views.forEach(view => {
    if (view.success || seenFailures.has(view.src)) return;
    seenFailures.add(view.src);
    const button = document.createElement('button');
    button.type = 'button'; button.className = 'failure-card';
    const image = document.createElement('img');
    image.src = view.preview || view.poster; image.alt = ''; image.loading = 'lazy';
    const title = document.createElement('strong');
    const note = document.createElement('span');
    button.append(image, title, note);
    button.addEventListener('click', () => {
      choose(pair);
      $('actual-comparison').scrollIntoView({behavior: window.matchMedia('(prefers-reduced-motion: reduce)').matches ? 'auto' : 'smooth'});
    });
    $('failure-cards').append(button);
    failureLabels.push(() => {
      title.textContent = tr(view.label, view.label_zh || view.label) + ' · ' + tr(pair.en, pair.zh);
      const m = view.failure_measurements;
      note.textContent = m ? tr(
        `Target bowl body rose up to ${m.max_bowl_body_rise_cm} cm. Final horizontal distance to plate center: ${m.final_bowl_plate_xy_cm} cm. Cause unverified.`,
        `目标碗刚体最高上升 ${m.max_bowl_body_rise_cm} 厘米。终点与盘中心水平距离 ${m.final_bowl_plate_xy_cm} 厘米。原因未确定。`)
        : tr('Success predicate false at the episode horizon · inspect pair', '回合达到步数上限时成功条件为假 · 查看配对');
    });
  }));
  if (failureLabels.length) $('failure-evidence').hidden = false;
  const updateLanguage = () => { labels(); failureLabels.forEach(update => update()); };
  $('real-play').addEventListener('click', () => play());
  $('real-pause').addEventListener('click', pause);
  $('real-replay').addEventListener('click', () => play(true));
  $('real-seek').addEventListener('input', async e => {
    const resume = playing; pause(); step = Number(e.target.value); labels();
    try { await load(); sync(); if (resume) play(); }
    catch (_) { $('real-error').textContent = tr('Video unavailable.', '视频不可用。'); }
  });
  document.querySelectorAll('[data-real-speed]').forEach(b => b.addEventListener('click', () => {
    if (playing) { origin = step; clock = performance.now(); }
    speed = Number(b.dataset.realSpeed); videos.forEach(v => { v.playbackRate = speed; });
    document.querySelectorAll('[data-real-speed]').forEach(x =>
      x.setAttribute('aria-pressed', String(x === b)));
  }));
  new MutationObserver(updateLanguage).observe(document.documentElement, {attributes:true, attributeFilter:['lang']});
  choose(selected);
  updateLanguage();
})();
