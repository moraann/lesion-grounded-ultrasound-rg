(function () {
  "use strict";

  const pkg = window.B2_REVIEW_PACKAGE || {};
  const names = {
    laterality: "侧别", location: "部位", composition: "成分",
    echogenicity: "回声", shape: "形状", margin: "边界/边缘",
    echogenic_foci: "强回声灶", vascularity: "血流"
  };
  const values = {
    laterality: { left: "左侧", right: "右侧", isthmus: "峡部", bilateral: "双侧" },
    location: { upper: "上部", middle: "中部", lower: "下部", junction: "交界", unspecified: "未明确" },
    composition: { cystic: "囊性", spongiform: "海绵状", mixed: "混合性", solid: "实性" },
    echogenicity: { anechoic: "无回声", hyperechoic: "高回声", isoechoic: "等回声", hypoechoic: "低回声", very_hypoechoic: "极低回声", mixed: "混合回声" },
    shape: { wider_than_tall: "宽大于高", taller_than_wide: "高大于宽" },
    margin: { smooth: "光滑", well_defined: "清楚", ill_defined: "不清", lobulated: "分叶", irregular: "不规则", extrathyroidal_extension: "甲状腺外侵犯" },
    echogenic_foci: { none: "无", comet_tail: "彗尾", macrocalcification: "粗大钙化", rim_calcification: "环形钙化", punctate_echogenic_foci: "点状强回声灶" },
    vascularity: { none: "无", minimal: "少量", internal: "内部", peripheral: "周边", mixed: "混合", abundant: "丰富" }
  };
  const reportStatuses = {
    present: "已明确描述", absent: "明确否定", uncertain: "表达不确定",
    not_mentioned: "报告未提及", not_assessable: "无法评估",
    not_acquired: "未采集", not_applicable: "不适用"
  };
  const imageStatuses = {
    unreviewed: "未核验", shown: "目标病灶可见",
    not_shown: "目标病灶未显示", uncertain: "不能确认对应"
  };
  const visualStatuses = {
    unreviewed: "未核验", visible: "图像可判读",
    not_assessable: "图像无法判读", image_not_shown: "病灶未显示",
    not_acquired: "未采集所需模态"
  };
  const explicit = new Set(["present", "absent", "uncertain"]);
  const slotOrder = Object.keys(names);
  const app = document.getElementById("app");
  const storageKey = "b2-medical-review-v5:" + pkg.package_id;
  let records = [];
  let caseIndex = 0;
  let lesionIndex = 0;
  let imageIndex = 0;
  let slotName = "laterality";
  let tab = "visual";
  let filter = "all";
  let overlayRank = 1;
  let drawMode = "";
  let drawStart = null;
  let zoom = 100;
  let panX = 0;
  let panY = 0;
  let panning = null;
  let saveTimer = null;
  let saveState = "审核包已载入";
  let notice = "";

  function clone(value) { return JSON.parse(JSON.stringify(value)); }
  function escape(value) {
    return String(value == null ? "" : value).replace(/&/g, "&amp;")
      .replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
  }
  function optionList(entries, selected) {
    return Object.entries(entries).map(function ([code, label]) {
      return '<option value="' + escape(code) + '"' + (String(selected) === code ? " selected" : "") + ">" + escape(label) + "</option>";
    }).join("");
  }
  function labelFor(name, value) {
    if (Array.isArray(value)) return value.map(function (item) { return values[name][item] || item; }).join("、");
    return values[name][value] || (value == null ? "" : value);
  }
  function emptyReportSlot() {
    return { value: null, status: "not_mentioned", source_span: null, evidence_level: "none", extractor_version: "medical-review" };
  }
  function emptyVisualSlot() {
    return { status: "unreviewed", value: null, image_ids: [], evidence: null };
  }
  function ensure(record) {
    record.medical_review = record.medical_review || {};
    record.medical_review.image_links = record.medical_review.image_links || {};
    record.medical_review.visual = record.medical_review.visual || {};
    record.verification = Object.assign(
      { status: "PENDING", reviewer_id_pseudonym: null, reviewer_role: "medical_reviewer", verified_at: null, notes: null },
      record.verification || {}
    );
    for (const lesion of record.gold_lesions) {
      lesion.slots = lesion.slots || {};
      for (const name of slotOrder) if (!lesion.slots[name]) lesion.slots[name] = emptyReportSlot();
      if (!record.medical_review.image_links[lesion.lesion_id]) {
        record.medical_review.image_links[lesion.lesion_id] = { status: "exam_level_only", linked_image_ids: [] };
      }
      const visual = record.medical_review.visual[lesion.lesion_id] ||
        (record.medical_review.visual[lesion.lesion_id] = { image_reviews: {}, slots: {} });
      for (const image of record.images) {
        if (!visual.image_reviews[image.image_id]) {
          visual.image_reviews[image.image_id] = {
            target_status: "unreviewed", modality: "unknown", b1_candidate: "", correction_box_xyxy_norm: null
          };
        }
      }
      for (const name of slotOrder) {
        if (!visual.slots[name]) visual.slots[name] = emptyVisualSlot();
      }
    }
    return record;
  }
  function load() {
    const originals = Array.isArray(pkg.records) ? pkg.records.map(function (r) { return ensure(clone(r)); }) : [];
    try {
      const saved = JSON.parse(localStorage.getItem(storageKey) || "null");
      if (saved && saved.package_id === pkg.package_id &&
          sameCases(saved.records, originals)) {
        saveState = "已恢复本机进度";
        return saved.records.map(ensure);
      }
    } catch (_) { saveState = "已载入原始审核包"; }
    return originals;
  }
  function sameCases(incoming, reference) {
    return Array.isArray(incoming) && incoming.length === reference.length &&
      incoming.every(function (r, i) {
        return r.report_id === reference[i].report_id && r.display_id === reference[i].display_id &&
          Array.isArray(r.images) && r.images.length === reference[i].images.length &&
          r.images.every(function (img, j) {
            return img.image_id === reference[i].images[j].image_id &&
              img.sha256 === reference[i].images[j].sha256 &&
              img.relative_path === reference[i].images[j].relative_path;
          });
      });
  }
  records = load();
  function current() { return records[caseIndex]; }
  function lesion() { return current().gold_lesions[lesionIndex]; }
  function image() { return current().images[imageIndex]; }
  function visual() { return current().medical_review.visual[lesion().lesion_id]; }
  function imageReview() { return visual().image_reviews[image().image_id]; }
  function visualSlot() { return visual().slots[slotName]; }
  function reportSlot() { return lesion().slots[slotName]; }
  function dirty() {
    const record = current();
    if (record.verification.status === "PENDING" || record.verification.status === "VERIFIED") {
      record.verification.status = "IN_PROGRESS";
      record.verification.verified_at = null;
    }
    saveState = "正在保存";
    clearTimeout(saveTimer);
    saveTimer = setTimeout(function () {
      try {
        localStorage.setItem(storageKey, JSON.stringify({ package_id: pkg.package_id, records: records }));
        saveState = "已自动保存 " + new Date().toLocaleTimeString("zh-CN");
      } catch (_) { saveState = "本机保存失败，请立即导出结果"; }
      const el = document.querySelector("[data-save]");
      if (el) el.textContent = saveState;
    }, 250);
  }
  function reportValid(record, item) {
    if (explicit.has(item.status)) {
      if (!item.source_span || !record.report_text.includes(item.source_span)) return false;
      if (item.status === "absent") {
        return item.value == null || item.value === "none" ||
          (Array.isArray(item.value) && item.value.length === 1 && item.value[0] === "none");
      }
      if (item.value == null) return item.status === "absent" || item.status === "uncertain";
      return !Array.isArray(item.value) || item.value.length > 0;
    }
    return item.value == null && !item.source_span;
  }
  function slotValid(record, lesionItem, name) {
    const item = record.medical_review.visual[lesionItem.lesion_id].slots[name];
    if (item.status === "unreviewed") return false;
    if (item.status !== "visible") return item.value == null &&
      !(item.image_ids || []).length && item.evidence == null;
    const selected = item.image_ids || [];
    const visibleImages = record.medical_review.visual[lesionItem.lesion_id].image_reviews;
    if (!selected.length || selected.some(function (id) {
      return !visibleImages[id] || visibleImages[id].target_status !== "shown";
    })) return false;
    if (item.evidence && (!selected.includes(item.evidence.image_id) ||
        !Array.isArray(item.evidence.box_xyxy_norm) ||
        item.evidence.box_xyxy_norm.length !== 4)) return false;
    if (name === "vascularity" && !selected.some(function (id) { return visibleImages[id].modality === "cdfi"; })) return false;
    const codes = values[name];
    if (name === "echogenic_foci") {
      return Array.isArray(item.value) && item.value.length > 0 &&
        item.value.every(function (v) { return Object.hasOwn(codes, v); }) &&
        !(item.value.includes("none") && item.value.length > 1);
    }
    return Object.hasOwn(codes, item.value);
  }
  function incomplete(record) {
    const issues = [];
    if (!String(record.verification.reviewer_id_pseudonym || "").trim()) issues.push("审核人代号");
    for (const l of record.gold_lesions) {
      if (!l.report_lesion_ref) issues.push(l.lesion_id + " 报告病灶指代");
      for (const name of slotOrder) {
        const item = l.slots[name];
        if (!reportValid(record, item) || (item.value != null &&
            (Array.isArray(item.value) ? !item.value.every(function (v) {
              return Object.hasOwn(values[name], v);
            }) : !Object.hasOwn(values[name], item.value))))
          issues.push(l.lesion_id + " " + names[name] + " 报告证据");
      }
      const v = record.medical_review.visual[l.lesion_id];
      for (const img of record.images) {
        const review = v.image_reviews[img.image_id];
        if (review.target_status === "unreviewed" || review.modality === "unknown") issues.push(l.lesion_id + " " + img.image_id + " 对应/模态");
        if (review.target_status === "shown" && !review.b1_candidate)
          issues.push(l.lesion_id + " " + img.image_id + " B1 候选");
      }
      for (const name of slotOrder) {
        if (!slotValid(record, l, name)) issues.push(l.lesion_id + " " + names[name] + " 视觉核验");
      }
    }
    return issues;
  }
  function reportEditor(record) {
    const slot = reportSlot();
    const isMulti = slotName === "echogenic_foci";
    const reportValue = isMulti ? (Array.isArray(slot.value) ? slot.value : []) : slot.value;
    const valueControl = isMulti
      ? '<div class="checks">' + Object.entries(values[slotName]).map(function ([code, label]) {
        return '<label><input type="checkbox" data-report-value="' + code + '"' +
          (reportValue.includes(code) ? " checked" : "") + ">" + escape(label) + "</label>";
      }).join("") + "</div>"
      : '<select data-report-value><option value="">请选择</option>' + optionList(values[slotName], reportValue) + "</select>";
    const sourceValid = !explicit.has(slot.status) ||
      (slot.source_span && record.report_text.includes(slot.source_span));
    return '<div class="editor-grid"><label>报告状态<select data-report-status>' +
      optionList(reportStatuses, slot.status) + "</select></label><label>报告标准值" +
      valueControl + "</label><label class=\"wide\">报告原文证据<input data-report-span value=\"" +
      escape(slot.source_span || "") + '" placeholder="复制连续原文短语">' +
      (!sourceValid ? '<small class="error">证据不是报告中的连续原文，请医生修正</small>' : "") +
      "</label></div>";
  }
  function visualEditor(record) {
    const slot = visualSlot();
    const isMulti = slotName === "echogenic_foci";
    const chosen = isMulti ? (Array.isArray(slot.value) ? slot.value : []) : slot.value;
    const valueControl = isMulti
      ? '<div class="checks">' + Object.entries(values[slotName]).map(function ([code, label]) {
        return '<label><input type="checkbox" data-visual-value="' + code + '"' +
          (chosen.includes(code) ? " checked" : "") + ">" + escape(label) + "</label>";
      }).join("") + "</div>"
      : '<select data-visual-value><option value="">请选择</option>' + optionList(values[slotName], chosen) + "</select>";
    const checks = record.images.map(function (img) {
      const state = visual().image_reviews[img.image_id];
      const checked = (slot.image_ids || []).includes(img.image_id);
      return '<label><input type="checkbox" data-slot-image="' + escape(img.image_id) + '"' +
        (checked ? " checked" : "") + (state.target_status !== "shown" ? " disabled" : "") +
        ">" + escape(img.label) + (state.modality === "cdfi" ? " · CDFI" : "") + "</label>";
    }).join("");
    const evidence = slot.evidence ? record.images.find(function (img) { return img.image_id === slot.evidence.image_id; }) : null;
    return '<div class="editor-grid"><label>视觉结论<select data-visual-status>' +
      optionList(visualStatuses, slot.status) + "</select></label><label>图像可判读值" +
      valueControl + '</label><div class="wide"><span class="field-label">支持图像</span><div class="checks">' +
      checks + '</div></div><div class="wide evidence-actions"><button data-action="draw-slot"' +
      (slot.status !== "visible" || imageReview().target_status !== "shown" ? " disabled" : "") +
      '>在当前图画槽位证据框</button><button data-action="clear-slot-box"' +
      (!slot.evidence ? " disabled" : "") + '>清除框</button><span>' +
      (evidence ? "已有证据框：" + escape(evidence.label) : "证据框可选；侧别/部位不强制框选") +
      "</span></div></div>";
  }
  function caseList() {
    return records.map(function (r, i) { return { r: r, i: i }; }).filter(function ({ r }) {
      return filter === "all" || (filter === "unfinished" ? r.verification.status !== "VERIFIED" : r.verification.status === "NEEDS_DISCUSSION");
    }).map(function ({ r, i }) {
      return '<button class="case-row ' + (caseIndex === i ? "active" : "") +
        '" data-case="' + i + '"><span>' + escape(r.display_id) + "</span><small>" +
        ({ VERIFIED: "已核验", NEEDS_DISCUSSION: "待讨论", IN_PROGRESS: "审核中", PENDING: "未开始" }[r.verification.status] || "未开始") +
        "</small></button>";
    }).join("");
  }
  function render() {
    if (!records.length) { app.innerHTML = "<p>审核包未载入病例。</p>"; return; }
    const r = current();
    if (!r.gold_lesions[lesionIndex]) lesionIndex = 0;
    const img = image();
    const ir = imageReview();
    const candidates = img.b1_candidates || [];
    const candidate = candidates.find(function (c) { return c.rank === overlayRank; });
    const report = reportSlot();
    const vis = visualSlot();
    const problems = incomplete(r);
    const done = records.filter(function (item) { return item.verification.status === "VERIFIED"; }).length;
    const error = notice ? '<div class="notice" role="status">' + escape(notice) + "</div>" : "";
    const mask = candidate && candidate.mask_path && overlayRank
      ? '<img class="mask" src="' + escape(candidate.mask_path) + '" alt="" aria-hidden="true">' : "";
    const frame = '<div class="image-frame" data-frame><img class="scan" src="' + escape(img.relative_path) +
      '" alt="' + escape(img.label) + '">' + mask +
      '<div class="boxes" data-boxes></div><div class="draft-box" data-draft></div></div>';
    app.innerHTML =
      '<header><div><strong>B2 · 甲状腺超声科研审核</strong><small>50 例 · train / gold_dev</small></div>' +
      '<div class="header-actions"><span data-save>' + escape(saveState) + '</span><strong>' + done + "/" + records.length +
      '</strong><label class="import">导入备份<input type="file" accept=".json,application/json" data-import></label>' +
      '<button data-action="export" class="primary">导出审核结果</button></div></header>' +
      error + '<main><aside class="queue"><div class="queue-title"><b>病例</b><select data-filter>' +
      optionList({ all: "全部", unfinished: "未完成", discussion: "待讨论" }, filter) +
      '</select></div><div class="queue-list">' + caseList() + "</div></aside>" +
      '<section class="content"><div class="case-title"><h1>' + escape(r.display_id) +
      '</h1><span>' + escape(r.verification.status) + "</span></div>" +
      '<section class="report"><div class="section-head"><h2>原始报告</h2><small>只读</small></div><p>' +
      escape(r.report_text) + '</p></section>' +
      '<section class="viewer"><div class="section-head"><h2>' + escape(img.label) +
      '</h2><small>原图 + 冻结 B1 候选，仅供核验</small></div>' +
      '<div class="image-stage ' + (drawMode ? "drawing" : "") + '" data-stage>' + frame + '</div>' +
      '<div class="viewer-tools"><button data-action="zoom-out" title="缩小">−</button>' +
      '<span>缩放 ' + zoom + '%</span><button data-action="zoom-in" title="放大">＋</button>' +
      '<button data-action="reset-view" title="适应窗口">⟲</button>' +
      '<label>候选掩膜<select data-overlay>' + optionList(
        { 0: "不显示", 1: "候选 1", 2: "候选 2", 3: "候选 3" }, overlayRank
      ) + '</select></label><span class="candidate-score">' +
      (candidate ? "候选 " + candidate.rank + " · B1 分数 " + candidate.score.toFixed(3) : "") +
      '</span></div>' +
      '<div class="thumbs">' + r.images.map(function (entry, i) {
        return '<button class="' + (i === imageIndex ? "active" : "") + '" data-image="' + i +
          '"><img src="' + escape(entry.relative_path) + '" alt=""><span>' + escape(entry.label) +
          "</span></button>";
      }).join("") + "</div>" +
      '<div class="image-review"><h3>当前图像与病灶</h3><div class="editor-grid">' +
      '<label>图像模态<select data-modality>' + optionList(
        { unknown: "待核验", b_mode: "B 模式", cdfi: "CDFI", other: "其他/不能判断" }, ir.modality
      ) + '</select></label><label>病灶是否显示<select data-target-status>' +
      optionList(imageStatuses, ir.target_status) + '</select></label>' +
      '<label>B1 哪个候选对应病灶<select data-b1-choice>' + optionList(
        { "": "未选择", "1": "候选 1", "2": "候选 2", "3": "候选 3", none: "均未命中" }, ir.b1_candidate
      ) + '</select></label><div class="box-tools"><button data-action="draw-lesion"' +
      (ir.target_status !== "shown" ? " disabled" : "") + '>画病灶修正框</button>' +
      '<button data-action="clear-lesion-box"' + (!ir.correction_box_xyxy_norm ? " disabled" : "") +
      '>清除修正框</button></div></div></div></section></section>' +
      '<aside class="inspector"><div class="section-head"><h2>病灶与槽位</h2><span class="lesion-actions">' +
      '<button data-action="add-lesion" title="新增病灶">＋</button>' +
      '<button data-action="remove-lesion" title="删除当前病灶"' +
      (r.gold_lesions.length < 2 ? " disabled" : "") + '>−</button></span></div>' +
      '<div class="lesions">' + r.gold_lesions.map(function (l, i) {
        return '<button class="' + (i === lesionIndex ? "active" : "") + '" data-lesion="' + i + '">' +
          escape(l.lesion_id) + "</button>";
      }).join("") + '</div><label class="lesion-ref">报告病灶指代<input data-lesion-ref value="' +
      escape(lesion().report_lesion_ref || "") + '"></label><div class="tabs">' +
      '<button data-tab="visual" class="' + (tab === "visual" ? "active" : "") + '">逐图视觉</button>' +
      '<button data-tab="report" class="' + (tab === "report" ? "active" : "") + '">报告抽取</button></div>' +
      '<div class="slot-list">' + slotOrder.map(function (name) {
        const item = tab === "visual" ? visual().slots[name] : lesion().slots[name];
        const status = tab === "visual" ? visualStatuses[item.status] : reportStatuses[item.status];
        return '<button data-slot="' + name + '" class="' + (slotName === name ? "active" : "") +
          '"><span>' + names[name] + '</span><small>' + escape(labelFor(name, item.value) || status || "") +
          "</small></button>";
      }).join("") + '</div><div class="slot-detail"><h3>' + names[slotName] +
      '</h3><small>' + (tab === "visual" ? "仅基于图像判读，与报告状态独立" : "仅核对报告原文，不代表视觉真值") +
      '</small>' + (tab === "visual" ? visualEditor(r) : reportEditor(r)) + "</div>" +
      '<section class="finish"><label>审核人代号<input data-reviewer value="' +
      escape(r.verification.reviewer_id_pseudonym || "") + '"></label><label>备注/争议<textarea data-notes>' +
      escape(r.verification.notes || "") + '</textarea></label><div class="finish-actions">' +
      '<button data-action="discussion">待讨论</button><button data-action="complete" class="primary"' +
      (problems.length ? " disabled" : "") + '>完成核验</button></div>' +
      (problems.length ? '<small>尚需核对 ' + problems.length + ' 项：' + escape(problems.slice(0, 3).join("、")) +
        (problems.length > 3 ? " 等" : "") + "</small>" : "<small>已满足完成条件</small>") +
      '</section></aside></main><footer><button data-action="prev"' +
      (caseIndex === 0 ? " disabled" : "") + '>← 上一例</button><span>报告标签与视觉标签分开保存；B1 候选未经医生确认</span>' +
      '<button data-action="next"' + (caseIndex === records.length - 1 ? " disabled" : "") + '>下一例 →</button></footer>';
    fitImage();
  }
  function fitImage() {
    const stage = document.querySelector("[data-stage]");
    const frame = document.querySelector("[data-frame]");
    const scan = frame && frame.querySelector(".scan");
    if (!stage || !frame || !scan) return;
    const apply = function () {
      const width = scan.naturalWidth || image().width || 1;
      const height = scan.naturalHeight || image().height || 1;
      const scale = Math.min((stage.clientWidth - 24) / width, (stage.clientHeight - 24) / height);
      frame.style.width = Math.floor(width * scale) + "px";
      frame.style.height = Math.floor(height * scale) + "px";
      frame.style.transform = "translate(" + panX + "px," + panY + "px) scale(" + zoom / 100 + ")";
      drawBoxes();
    };
    scan.addEventListener("load", apply, { once: true });
    if (scan.complete && scan.naturalWidth) apply();
  }
  function drawBoxes() {
    const layer = document.querySelector("[data-boxes]");
    if (!layer) return;
    const correction = imageReview().correction_box_xyxy_norm;
    const evidence = visualSlot().evidence;
    const boxes = [];
    if (correction) boxes.push([correction, "医生病灶框", "lesion-box"]);
    if (evidence && evidence.image_id === image().image_id) boxes.push([evidence.box_xyxy_norm, names[slotName], "slot-box"]);
    layer.innerHTML = boxes.map(function ([box, name, cls]) {
      return '<div class="annotation-box ' + cls + '" style="left:' + (box[0] * 100) + "%;top:" +
        (box[1] * 100) + "%;width:" + ((box[2] - box[0]) * 100) + "%;height:" +
        ((box[3] - box[1]) * 100) + '%"><span>' + escape(name) + "</span></div>";
    }).join("");
  }
  function selectCase(index) {
    caseIndex = index; lesionIndex = 0; imageIndex = 0; slotName = "laterality";
    zoom = 100; panX = 0; panY = 0; drawMode = ""; notice = ""; render();
  }
  function clearVisual(item, status) {
    item.status = status;
    if (status !== "visible") { item.value = null; item.image_ids = []; item.evidence = null; }
  }
  function setReportStatus(status) {
    const item = reportSlot();
    item.status = status;
    if (!explicit.has(status)) {
      item.value = null; item.source_span = null; item.evidence_level = "none";
    } else item.evidence_level = "explicit";
    dirty(); render();
  }
  function updateValue(item, code, checked) {
    const currentValues = Array.isArray(item.value) ? item.value : [];
    const next = checked ? currentValues.concat(code) :
      currentValues.filter(function (v) { return v !== code; });
    item.value = code === "none" && checked ? ["none"] :
      Array.from(new Set(next.filter(function (v) { return !(checked && v === "none"); })));
    if (!item.value.length) item.value = null;
  }
  function exportResults() {
    clearTimeout(saveTimer);
    try { localStorage.setItem(storageKey, JSON.stringify({ package_id: pkg.package_id, records: records })); }
    catch (_) { /* Download remains available if browser storage is full. */ }
    const payload = {
      protocol: "b2r.medical-visual-review-export.v2",
      package_id: pkg.package_id,
      source_split: "gold_dev",
      exported_at: new Date().toISOString(),
      summary: {
        records: records.length,
        verified: records.filter(function (r) { return r.verification.status === "VERIFIED"; }).length,
        needs_discussion: records.filter(function (r) { return r.verification.status === "NEEDS_DISCUSSION"; }).length
      },
      records: records
    };
    const url = URL.createObjectURL(new Blob([JSON.stringify(payload, null, 2)], { type: "application/json" }));
    const a = document.createElement("a");
    a.href = url;
    a.download = "B2_MEDICAL_VISUAL_REVIEW_" + new Date().toISOString().slice(0, 10) + ".json";
    a.click();
    setTimeout(function () { URL.revokeObjectURL(url); }, 1000);
    saveState = "审核结果已导出"; render();
  }
  function importBackup(file) {
    const reader = new FileReader();
    reader.onload = function () {
      try {
        const payload = JSON.parse(reader.result);
        if (payload.package_id !== pkg.package_id || !sameCases(payload.records, records)) {
          throw new Error("审核包不匹配");
        }
        records = payload.records.map(ensure);
        selectCase(0); dirty();
        notice = "已恢复当前审核包的备份"; render();
      } catch (error) { notice = "导入失败：" + error.message; render(); }
    };
    reader.readAsText(file, "utf-8");
  }
  function drawingPoint(event) {
    const bounds = document.querySelector("[data-frame]").getBoundingClientRect();
    return [
      Math.max(0, Math.min(1, (event.clientX - bounds.left) / bounds.width)),
      Math.max(0, Math.min(1, (event.clientY - bounds.top) / bounds.height))
    ];
  }
  app.addEventListener("click", function (event) {
    const target = event.target.closest("[data-action], [data-case], [data-image], [data-slot], [data-tab], [data-lesion]");
    if (!target) return;
    if (target.dataset.case != null) { selectCase(Number(target.dataset.case)); return; }
    if (target.dataset.image != null) {
      imageIndex = Number(target.dataset.image); zoom = 100; panX = 0; panY = 0; drawMode = ""; render(); return;
    }
    if (target.dataset.slot != null) { slotName = target.dataset.slot; drawMode = ""; render(); return; }
    if (target.dataset.tab != null) { tab = target.dataset.tab; drawMode = ""; render(); return; }
    if (target.dataset.lesion != null) { lesionIndex = Number(target.dataset.lesion); drawMode = ""; render(); return; }
    switch (target.dataset.action) {
      case "export": exportResults(); return;
      case "prev": if (caseIndex) selectCase(caseIndex - 1); return;
      case "next": if (caseIndex < records.length - 1) selectCase(caseIndex + 1); return;
      case "zoom-in": zoom = Math.min(400, zoom + 25); fitImage(); return;
      case "zoom-out": zoom = Math.max(25, zoom - 25); fitImage(); return;
      case "reset-view": zoom = 100; panX = 0; panY = 0; fitImage(); return;
      case "draw-lesion":
      case "draw-slot":
        zoom = 100; panX = 0; panY = 0;
        drawMode = target.dataset.action === "draw-lesion" ? "lesion" : "slot";
        notice = "在原图上拖出矩形框；再次切换图像可取消";
        render(); return;
      case "clear-lesion-box": imageReview().correction_box_xyxy_norm = null; dirty(); render(); return;
      case "clear-slot-box": visualSlot().evidence = null; dirty(); render(); return;
      case "discussion":
        current().verification.status = "NEEDS_DISCUSSION";
        current().verification.verified_at = null; dirty(); render(); return;
      case "complete": {
        const issues = incomplete(current());
        if (issues.length) { notice = "仍有未完成项：" + issues.slice(0, 4).join("、"); render(); return; }
        current().verification.status = "VERIFIED";
        current().verification.verified_at = new Date().toISOString();
        current().verification.reviewer_role = "medical_reviewer";
        saveState = "正在保存";
        clearTimeout(saveTimer);
        saveTimer = setTimeout(function () {
          try {
            localStorage.setItem(storageKey, JSON.stringify({ package_id: pkg.package_id, records: records }));
            saveState = "已自动保存 " + new Date().toLocaleTimeString("zh-CN");
          } catch (_) { saveState = "本机保存失败，请立即导出结果"; }
          const el = document.querySelector("[data-save]");
          if (el) el.textContent = saveState;
        }, 250);
        render(); return;
      }
      case "add-lesion": {
        const id = "L" + String(Math.max(0, ...current().gold_lesions.map(function (l) {
          return Number(l.lesion_id.slice(1)) || 0;
        })) + 1).padStart(2, "0");
        current().gold_lesions.push({ lesion_id: id, report_lesion_ref: "", slots: {} });
        ensure(current()); lesionIndex = current().gold_lesions.length - 1; dirty(); render(); return;
      }
      case "remove-lesion":
        if (current().gold_lesions.length < 2 || !confirm("删除当前病灶及其核验数据？")) return;
        delete current().medical_review.visual[lesion().lesion_id];
        delete current().medical_review.image_links[lesion().lesion_id];
        current().gold_lesions.splice(lesionIndex, 1);
        lesionIndex = Math.min(lesionIndex, current().gold_lesions.length - 1);
        dirty(); render(); return;
    }
  });
  app.addEventListener("input", function (event) {
    const t = event.target;
    if (t.matches("[data-lesion-ref]")) {
      lesion().report_lesion_ref = t.value;
      for (const item of Object.values(lesion().slots)) item.report_lesion_ref = t.value || null;
      dirty();
    } else if (t.matches("[data-report-span]")) {
      reportSlot().source_span = t.value || null; dirty();
    } else if (t.matches("[data-reviewer]")) {
      current().verification.reviewer_id_pseudonym = t.value.trim() || null; dirty();
    } else if (t.matches("[data-notes]")) {
      current().verification.notes = t.value || null; dirty();
    }
  });
  app.addEventListener("change", function (event) {
    const t = event.target;
    if (t.matches("[data-import]")) { if (t.files[0]) importBackup(t.files[0]); return; }
    if (t.matches("[data-filter]")) { filter = t.value; render(); return; }
    if (t.matches("[data-overlay]")) { overlayRank = Number(t.value); render(); return; }
    if (t.matches("[data-modality]")) { imageReview().modality = t.value; dirty(); render(); return; }
    if (t.matches("[data-target-status]")) {
      imageReview().target_status = t.value;
      if (t.value !== "shown") {
        imageReview().b1_candidate = "";
        imageReview().correction_box_xyxy_norm = null;
        for (const v of Object.values(visual().slots)) {
          v.image_ids = (v.image_ids || []).filter(function (id) { return id !== image().image_id; });
          if (v.evidence && v.evidence.image_id === image().image_id) v.evidence = null;
        }
      }
      const link = current().medical_review.image_links[lesion().lesion_id];
      link.linked_image_ids = Object.entries(visual().image_reviews)
        .filter(function ([, item]) { return item.target_status === "shown"; })
        .map(function ([id]) { return id; });
      link.status = link.linked_image_ids.length ? "linked" : "exam_level_only";
      dirty(); render(); return;
    }
    if (t.matches("[data-b1-choice]")) { imageReview().b1_candidate = t.value; dirty(); render(); return; }
    if (t.matches("[data-report-status]")) { setReportStatus(t.value); return; }
    if (t.matches("[data-report-value]")) {
      if (slotName === "echogenic_foci") updateValue(reportSlot(), t.dataset.reportValue, t.checked);
      else reportSlot().value = t.value || null;
      dirty(); render(); return;
    }
    if (t.matches("[data-visual-status]")) {
      clearVisual(visualSlot(), t.value); dirty(); render(); return;
    }
    if (t.matches("[data-visual-value]")) {
      if (slotName === "echogenic_foci") updateValue(visualSlot(), t.dataset.visualValue, t.checked);
      else visualSlot().value = t.value || null;
      dirty(); render(); return;
    }
    if (t.matches("[data-slot-image]")) {
      const ids = new Set(visualSlot().image_ids || []);
      if (t.checked) ids.add(t.dataset.slotImage);
      else ids.delete(t.dataset.slotImage);
      visualSlot().image_ids = Array.from(ids);
      if (visualSlot().evidence && !ids.has(visualSlot().evidence.image_id)) visualSlot().evidence = null;
      dirty(); render();
    }
  });
  app.addEventListener("pointerdown", function (event) {
    const stage = event.target.closest("[data-stage]");
    if (!stage || event.button !== 0) return;
    if (drawMode) {
      drawStart = { pointerId: event.pointerId, start: drawingPoint(event) };
      stage.setPointerCapture(event.pointerId);
    } else {
      panning = { pointerId: event.pointerId, x: event.clientX, y: event.clientY, panX: panX, panY: panY };
      stage.setPointerCapture(event.pointerId);
    }
  });
  app.addEventListener("pointermove", function (event) {
    if (drawStart && event.pointerId === drawStart.pointerId) {
      const end = drawingPoint(event);
      const x1 = Math.min(drawStart.start[0], end[0]);
      const y1 = Math.min(drawStart.start[1], end[1]);
      const draft = document.querySelector("[data-draft]");
      draft.style.cssText = "display:block;left:" + x1 * 100 + "%;top:" + y1 * 100 +
        "%;width:" + Math.abs(end[0] - drawStart.start[0]) * 100 + "%;height:" +
        Math.abs(end[1] - drawStart.start[1]) * 100 + "%";
    } else if (panning && event.pointerId === panning.pointerId) {
      panX = panning.panX + event.clientX - panning.x;
      panY = panning.panY + event.clientY - panning.y;
      const frame = document.querySelector("[data-frame]");
      frame.style.transform = "translate(" + panX + "px," + panY + "px) scale(" + zoom / 100 + ")";
    }
  });
  function stopPointer(event) {
    if (drawStart && event.pointerId === drawStart.pointerId) {
      const end = drawingPoint(event);
      const box = [
        Math.min(drawStart.start[0], end[0]), Math.min(drawStart.start[1], end[1]),
        Math.max(drawStart.start[0], end[0]), Math.max(drawStart.start[1], end[1])
      ];
      if ((box[2] - box[0]) > 0.01 && (box[3] - box[1]) > 0.01) {
        if (drawMode === "lesion") imageReview().correction_box_xyxy_norm = box;
        else {
          visualSlot().evidence = { image_id: image().image_id, box_xyxy_norm: box };
          visualSlot().image_ids = Array.from(new Set((visualSlot().image_ids || []).concat(image().image_id)));
        }
        dirty();
      }
      drawStart = null; drawMode = ""; notice = ""; render();
    } else if (panning && event.pointerId === panning.pointerId) panning = null;
  }
  app.addEventListener("pointerup", stopPointer);
  app.addEventListener("pointercancel", stopPointer);
  app.addEventListener("wheel", function (event) {
    if (!event.target.closest("[data-stage]") || drawMode) return;
    event.preventDefault();
    zoom = Math.max(25, Math.min(400, zoom + (event.deltaY < 0 ? 15 : -15)));
    fitImage();
  }, { passive: false });
  window.addEventListener("resize", fitImage);
  render();
})();
