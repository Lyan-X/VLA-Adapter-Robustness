/* Local visual evidence and bilingual interactions. All media are original renderings. */
(() => {
  "use strict";
  const data=window.VLA_SHOWCASE;
  if(!data)return;
  const $=id=>document.getElementById(id);
  const zh=()=>document.documentElement.lang.toLowerCase().startsWith("zh");
  const tr=(en,cn)=>zh()?cn:en;
  const catNames={
    "Standard":"标准环境","Camera Viewpoints":"相机视角","Light Conditions":"光照条件",
    "Background Textures":"背景纹理","Sensor Noise":"传感器噪声","Robot Initial States":"机器人初始状态"
  };
  const galleryInfo={
    "Standard":["standard","Clean Spatial reference. The drawing explains a condition and is not a recorded frame.","干净 Spatial 参考。此图用于解释条件，未使用实验画面。"],
    "Camera Viewpoints":["camera","A different camera pose changes the view. The diagram is conceptual.","相机位姿变化会改变视角。此图为概念示意。"],
    "Light Conditions":["light","Lighting changes the appearance of the same workspace. The diagram is conceptual.","光照改变同一工作区的外观。此图为概念示意。"],
    "Background Textures":["background","Background materials vary in the benchmark. The pattern is an original schematic.","基准中的背景材质会变化。图案为原创示意。"],
    "Sensor Noise":["noise","Noise perturbs visual observations. The dots are schematic and do not reproduce a sensor frame.","噪声扰动视觉观测。图中颗粒为示意，并非传感器画面。"],
    "Robot Initial States":["initial","The robot begins in a different configuration. Dashed lines indicate an illustrative reference.","机器人从不同构型开始。虚线表示概念参考构型。"]
  };
  const tasks={
    "plus-2284":["Pick the black bowl next to the ramekin and place it on the plate.","拿起小盅旁的黑碗并放到盘子上。"],
    "plus-1631":["Pick the black bowl on the stove and place it on the plate.","拿起炉具上的黑碗并放到盘子上。"],
    "plus-0560":["Pick the black bowl next to the plate and place it on the plate.","拿起盘子旁的黑碗并放到盘子上。"],
    "plus-0947":["Pick the black bowl on the wooden cabinet and place it on the plate.","拿起木柜上的黑碗并放到盘子上。"]
  };
  let selected=data.cases.find(c=>c.id==="plus-1631")||data.cases[0];
  let speed=1, time=0, playing=false, baseTime=0, baseClock=0, raf=0, generation=0, loading=null;
  let breakdownSeed="S1", openCategory="Standard";
  const videos=()=>[$("pair-c1"),$("pair-c2")];
  const duration=()=>Math.max(selected.branches.C1.duration,selected.branches.C2.duration);
  const fmt=n=>Number(n).toFixed(2);
  const status=v=>v?tr("Success","成功"):tr("Failure","失败");
  const caseTitle=c=>catNames[c.category]||c.category;
  function el(tag,cls,text){
    const n=document.createElement(tag);
    if(cls)n.className=cls;
    if(text!==undefined)n.textContent=text;
    return n;
  }
  function staticLanguage(){
    document.querySelectorAll("[data-en][data-zh]").forEach(n=>{n.textContent=zh()?n.dataset.zh:n.dataset.en;});
    document.querySelectorAll("[data-aria-en][data-aria-zh]").forEach(n=>n.setAttribute("aria-label",zh()?n.dataset.ariaZh:n.dataset.ariaEn));
    $("gallery-close").setAttribute("aria-label",tr("Close scene details","关闭场景详情"));
  }
  function renderPicker(){
    const box=$("case-picker");box.replaceChildren();
    data.cases.forEach((c,i)=>{
      const b=el("button","",tr("Case "+(i+1),"案例 "+(i+1))+" · "+(zh()?catNames[c.category]:c.category));
      b.type="button";b.dataset.case=c.id;b.setAttribute("aria-pressed",String(c===selected));
      b.addEventListener("click",()=>choose(c));box.append(b);
    });
  }
  function pairLabels(){
    const task=tasks[selected.id]||[selected.task,selected.task];
    $("pair-task").textContent=(zh()?task[1]:task[0])+" · "+(zh()?catNames[selected.category]:selected.category);
    for(const b of ["C1","C2"]){
      const v=selected.branches[b];
      $("pair-"+b.toLowerCase()+"-result").textContent=" · "+status(v.success)+" · "+fmt(v.duration)+" s";
    }
    $("pair-provenance").textContent=
      "Plus-Final · S1 · 10k · "+selected.id+" · "+tr("pair seed","配对种子")+" "+selected.pair_seed+
      " · "+tr("pair key","配对键")+" "+selected.pair_key+
      " · "+tr("initial state SHA-256","初始状态 SHA-256")+" "+selected.initial_state_hash+
      " · "+tr("Source: frozen episode records and archived measured EEF traces.","来源为冻结逐局记录与归档实测末端轨迹。");
  }
  function renderTime(){
    $("pair-time").textContent=fmt(time)+" s";
    $("pair-seek").value=String(Math.min(duration(),time));
    for(const b of ["C1","C2"]){
      const d=selected.branches[b].duration;
      $("pair-"+b.toLowerCase()+"-status").textContent=time>=d&&time>0
        ?tr("Ended · final frame held","已结束 · 保留最后一帧")
        :tr("Recorded trajectory · ","记录轨迹 · ")+fmt(Math.min(time,d))+" s";
    }
  }
  function seekVideos(){
    videos().forEach((v,i)=>{
      if(v.readyState<1||!Number.isFinite(v.duration))return;
      const b=i?"C2":"C1",end=selected.branches[b].duration;
      const target=Math.max(0,Math.min(time,end,Math.max(0,v.duration-.025)));
      if(Math.abs(v.currentTime-target)>.09||!playing){try{v.currentTime=target;}catch(e){}}
      if(time>=end&&playing)v.pause();
    });
    renderTime();
  }
  function pause(){
    playing=false;cancelAnimationFrame(raf);
    videos().forEach(v=>v.pause());
  }
  function choose(c){
    pause();generation++;selected=c;time=0;loading=null;
    videos().forEach((v,i)=>{
      v.removeAttribute("src");v.load();
      const b=i?"C2":"C1";
      v.poster="./media/"+c.id+"-"+b+".webp";
      v.playbackRate=speed;
    });
    $("pair-seek").max=String(duration());
    $("pair-error").textContent="";
    renderPicker();pairLabels();renderTime();
  }
  function ensureLoaded(){
    if(loading)return loading;
    const g=generation;
    loading=Promise.all(videos().map((v,i)=>new Promise((resolve,reject)=>{
      if(v.readyState>=1){resolve();return;}
      const clean=()=>{clearTimeout(timer);v.removeEventListener("loadedmetadata",ok);v.removeEventListener("error",bad);};
      const ok=()=>{clean();resolve();};
      const bad=()=>{clean();reject(new Error("video metadata"));};
      const timer=setTimeout(bad,10000);
      v.addEventListener("loadedmetadata",ok,{once:true});v.addEventListener("error",bad,{once:true});
      v.src="./media/"+selected.id+"-"+(i?"C2":"C1")+".mp4";v.load();
    }))).then(()=>{if(g!==generation)throw new Error("selection changed");seekVideos();});
    return loading;
  }
  function tick(now){
    if(!playing)return;
    time=Math.min(duration(),baseTime+(now-baseClock)*speed/1000);
    seekVideos();
    if(time>=duration()){pause();return;}
    raf=requestAnimationFrame(tick);
  }
  async function play(reset=false){
    if(reset||time>=duration())time=0;
    try{
      await ensureLoaded();
      seekVideos();
      videos().forEach((v,i)=>{
        v.playbackRate=speed;
        if(time<selected.branches[i?"C2":"C1"].duration)v.play().catch(()=>{});
      });
      baseTime=time;baseClock=performance.now();playing=true;
      cancelAnimationFrame(raf);raf=requestAnimationFrame(tick);
      $("pair-error").textContent="";
    }catch(e){
      pause();$("pair-error").textContent=tr("Video could not be loaded. Retry playback.","视频加载失败，请重试播放。");
      loading=null;
    }
  }
  function setSpeed(value){
    if(playing){baseTime=time;baseClock=performance.now();}
    speed=Number(value);
    videos().forEach(v=>{v.playbackRate=speed;});
    document.querySelectorAll("[data-speed]").forEach(b=>b.setAttribute("aria-pressed",String(Number(b.dataset.speed)===speed)));
  }
  function signed(n){return (n>0?"+":n<0?"−":"")+Math.abs(n).toFixed(2);}
  function renderBreakdown(){
    const box=$("breakdown-chart");box.replaceChildren();
    const seeds=breakdownSeed==="both"?["S0","S1"]:[breakdownSeed];
    seeds.forEach(seed=>{
      data.breakdown.filter(r=>r.seed===seed).forEach(r=>{
        const row=el("div","breakdown-row");row.dataset.categoryRow=r.category;
        const cat=el("button","category-link",(breakdownSeed==="both"?seed+" · ":"")+(zh()?catNames[r.category]:r.category));
        cat.type="button";cat.dataset.category=r.category;cat.addEventListener("click",()=>openGallery(r.category));row.append(cat);
        const bars=el("div","breakdown-bars");
        for(const b of ["C1","C2"]){
          const line=el("div","bar-line"),track=el("div","bar-track"),fill=el("div","bar-fill "+b.toLowerCase());
          const n=r[b+"_success"],pct=r[b+"_percent"];
          fill.style.width=pct+"%";track.append(fill);
          const value=el("span","bar-value",n+"/"+r.n+" · "+pct.toFixed(2)+"%");
          value.title=b+" "+pct.toFixed(2)+"%";
          line.setAttribute("aria-label",b+" "+n+"/"+r.n+" "+pct.toFixed(2)+"%");
          line.append(track,value);bars.append(line);
        }
        row.append(bars,el("span","delta",signed(r.difference_pp)+" pp"));box.append(row);
      });
    });
    document.querySelectorAll("[data-breakdown-seed]").forEach(b=>b.setAttribute("aria-pressed",String(b.dataset.breakdownSeed===breakdownSeed)));
  }
  function openGallery(category){
    openCategory=category;
    const info=galleryInfo[category], img=$("gallery-large");
    img.hidden=true; img.removeAttribute("src");
    $("gallery-dialog-title").textContent=zh()?catNames[category]:category;
    $("gallery-dialog-description").textContent=category==="Standard"
      ?tr("Recorded policy inputs are shown in the observation section.","策略输入展示在观测章节。")
      :tr("This category is summarized from the frozen Plus-Final episode records.","此类别统计来自冻结的 Plus-Final 逐局记录。");
    const row=data.breakdown.find(r=>r.seed==="S1"&&r.category===category);
    $("gallery-dialog-scope").textContent=row?"S1 · C1 "+row.C1_success+"/"+row.n+" · C2 "+row.C2_success+"/"+row.n:"";
    $("gallery-related").textContent=tr("View related evidence","查看相关证据");
    if(!$("gallery-dialog").open)$("gallery-dialog").showModal();
  }
  function related(){
    const category=openCategory,c=data.cases.find(x=>x.category===category);
    $("gallery-dialog").close();
    if(c){choose(c);$("comparison").closest("details").open=true;$("comparison").scrollIntoView({behavior:"smooth"});}
    else (category==="Standard"?$("visual-teaser"):$("perturbations")).scrollIntoView({behavior:"smooth"});
  }
  function spark(values,b){
    const ns="http://www.w3.org/2000/svg";
    const svg=document.createElementNS(ns,"svg");svg.setAttribute("viewBox","0 0 360 105");svg.classList.add("failure-plot");
    svg.setAttribute("role","img");svg.setAttribute("aria-label",tr("Measured EEF height over time","实测末端高度随时间变化"));
    const lo=Math.min(...values)-.025,hi=Math.max(...values)+.025;
    const y=v=>76-(v-lo)/(hi-lo)*57;
    const line=document.createElementNS(ns,"path");
    line.setAttribute("d",values.map((v,i)=>(i?"L":"M")+(16+i*328/(values.length-1)).toFixed(1)+" "+y(v).toFixed(1)).join(" "));
    line.setAttribute("fill","none");line.setAttribute("stroke",b==="C1"?"#09796f":"#b34d23");line.setAttribute("stroke-width","2.8");
    const axis=document.createElementNS(ns,"path");axis.setAttribute("d","M16 17 V77 H344");axis.setAttribute("stroke","#a9bbc4");axis.setAttribute("fill","none");
    svg.append(axis,line);
    for(const [x,yv,txt,anchor] of [[16,96,"0 s","start"],[344,96,"t","end"],[18,13,tr("EEF height","末端高度"),"start"]]){
      const label=document.createElementNS(ns,"text");label.setAttribute("x",x);label.setAttribute("y",yv);
      label.setAttribute("text-anchor",anchor);label.setAttribute("font-size","11");label.setAttribute("fill","#56636e");label.textContent=txt;svg.append(label);
    }
    return svg;
  }
  function renderFailures(){
    const box=$("failure-cases");box.replaceChildren();
    data.cases.forEach(c=>["C1","C2"].forEach(b=>{
      const r=c.branches[b];if(r.success)return;
      const card=el("article","failure-item");card.dataset.failure=c.id+"-"+b;
      const desc=el("div","");
      desc.append(el("h3","",b+" · "+c.id+" · "+(zh()?catNames[c.category]:c.category)));
      desc.append(el("p","",tr("Observed: 220 policy steps, predicate false. EEF z ","观察到 220 个策略步，成功谓词为假。末端 z ")+
        r.z_start.toFixed(3)+" → "+r.z_end.toFixed(3)+" m; "+tr("peak ","峰值 ")+r.z_max.toFixed(3)+" m."));
      desc.append(el("p","muted",tr("Possible explanation: the end effector descended before the goal was met. Object and contact states were not logged, so the cause is unverified.","可能解释：末端下降时任务尚未完成。日志未记录物体和接触状态，无法确认原因。")));
      desc.append(el("p","muted",tr("Evidence: Plus-Final · S1 · pair ","证据：Plus-Final · S1 · 配对 ")+c.pair_key.slice(0,12)+"…"));
      const button=el("button","outline-button",tr("View paired trajectory","查看配对轨迹"));button.type="button";
      button.addEventListener("click",()=>{choose(c);$("comparison").scrollIntoView({behavior:"smooth"});});
      desc.append(button);
      const fig=el("figure","");fig.append(spark(r.height_series,b),el("figcaption","muted",tr("Measured EEF height · 0–","实测末端高度 · 0–")+fmt(r.duration)+" s"));
      card.append(desc,fig);box.append(card);
    }));
  }
  function updateLanguage(){
    staticLanguage();renderPicker();pairLabels();renderTime();renderBreakdown();renderFailures();
    if($("gallery-dialog").open)openGallery(openCategory);
  }
  document.querySelectorAll("[data-gallery]").forEach(b=>b.addEventListener("click",()=>openGallery(b.dataset.gallery)));
  $("gallery-close").addEventListener("click",()=>$("gallery-dialog").close());
  $("gallery-related").addEventListener("click",related);
  $("pair-play").addEventListener("click",()=>play());
  $("pair-pause").addEventListener("click",pause);
  $("pair-replay").addEventListener("click",()=>play(true));
  $("pair-seek").addEventListener("input",async e=>{
    const wasPlaying=playing;pause();time=Number(e.target.value);renderTime();
    try{await ensureLoaded();seekVideos();if(wasPlaying)play();}catch(e){$("pair-error").textContent=tr("Video unavailable.","视频不可用。");}
  });
  document.querySelectorAll("[data-speed]").forEach(b=>b.addEventListener("click",()=>setSpeed(b.dataset.speed)));
  document.querySelectorAll("[data-breakdown-seed]").forEach(b=>b.addEventListener("click",()=>{
    breakdownSeed=b.dataset.breakdownSeed;renderBreakdown();
  }));
  choose(selected);updateLanguage();
  new MutationObserver(updateLanguage).observe(document.documentElement,{attributes:true,attributeFilter:["lang"]});
  const hero=$("hero-video"),motion=matchMedia("(prefers-reduced-motion: reduce)");
  if(!motion.matches){hero.muted=true;hero.play().catch(()=>{});}
  motion.addEventListener("change",e=>{if(e.matches)hero.pause();});
})();

