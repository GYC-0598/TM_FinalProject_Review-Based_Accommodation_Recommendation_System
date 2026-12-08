"use strict";

const aspects = {
  Cleanliness: "清潔度", Location: "地點", Quietness: "安靜度", Service: "服務",
  Facilities: "設施", Value: "性價比", "Wi-Fi": "Wi-Fi",
};
const modelName = { bert: "微調 BERT", bert_frozen: "凍結 BERT", tfidf: "TF-IDF + LR", rating: "整體星等" };
const defaults = [5, 4, 4, 2, 3, 4, 2];
const $ = (id) => document.getElementById(id);
const fixed = (value) => value == null ? "—" : Number(value).toFixed(4);
const percent = (value) => `${Math.round(value * 100)}%`;

function element(tag, text, className) {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  if (className) node.className = className;
  return node;
}

function setNotice(id, message = "") {
  const node = $(id);
  node.textContent = message;
  node.hidden = !message;
}

async function request(path, payload) {
  const response = await fetch(path, payload === undefined ? {} : {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload),
  });
  const data = await response.json();
  if (!response.ok) {
    const message = Array.isArray(data.detail) ? data.detail[0]?.msg?.replace(/^Value error, /, "") : data.detail;
    throw new Error(typeof message === "string" ? message : "服務暫時無法完成請求。");
  }
  return data;
}

function showView() {
  const destinations = ["recommend", "analyze", "results"];
  const hash = location.hash.slice(1);
  const current = destinations.includes(hash) ? hash : "recommend";
  document.querySelectorAll("[data-view]").forEach((view) => { view.hidden = view.dataset.view !== current; });
  document.querySelectorAll("nav a").forEach((link) => {
    if (link.hash === `#${current}`) link.setAttribute("aria-current", "page");
    else link.removeAttribute("aria-current");
  });
  if (current === "results" && !experimentsRequested) loadExperiments();
}

function makeSliders(names) {
  $("sliders").replaceChildren(...names.map((aspect, index) => {
    const row = element("div", undefined, "slider-row");
    const label = element("label", aspects[aspect]);
    const slider = element("input");
    const value = element("output", defaults[index]);
    slider.id = `weight-${index}`;
    slider.name = aspect;
    Object.assign(slider, { type: "range", min: "0", max: "5", step: "1", value: String(defaults[index]) });
    label.htmlFor = slider.id;
    value.setAttribute("for", slider.id);
    slider.addEventListener("input", () => { value.value = slider.value; });
    row.append(label, slider, value);
    return row;
  }));
}

function configureModels(id, models, feature) {
  const select = $(id);
  select.replaceChildren(...models.filter((model) => model[feature]).map((model) => {
    const option = element("option", modelName[model.id]);
    option.value = model.id;
    return option;
  }));
  const form = select.closest("form");
  form.querySelector("[type=submit]").disabled = select.options.length === 0;
  if (!select.options.length) {
    setNotice(feature === "analysis" ? "analysis-error" : "recommend-error", "沒有可用的模型或房源特徵。");
  }
}

function listingCard(item) {
  const card = element("li", undefined, "listing-card");
  const header = element("div", undefined, "listing-top");
  const info = element("div");
  const title = element("h3");
  if (item.url) {
    const link = element("a", item.name);
    Object.assign(link, { href: item.url, target: "_blank", rel: "noopener noreferrer" });
    title.append(link);
  } else title.textContent = item.name;
  info.append(title, element("p", `${item.district} · ${item.room_type} · ${item.accommodates} 人 · ★ ${item.rating.toFixed(2)}`, "listing-meta"));
  const match = element("div", undefined, "match");
  match.append(element("strong", percent(item.score)), element("small", "加權分數"));
  header.append(element("span", item.rank, "rank"), info, match);
  const details = element("details");
  details.append(element("summary", `七面向分數 · ${item.review_count} 則樣本評論`));
  const evidence = element("ul", undefined, "evidence");
  Object.entries(item.aspects).forEach(([aspect, result]) => {
    const support = result.opinion_count ? `${result.opinion_count} 句正負證據` : "無正負證據";
    evidence.append(element("li", `${aspects[aspect]} ${percent(result.score)} · ${support}`));
  });
  details.append(evidence);
  card.append(header, details);
  return card;
}

async function runRecommendation(event) {
  event?.preventDefault();
  const select = $("recommend-model");
  const button = $("recommend-form").querySelector("[type=submit]");
  if (!select.value || button.disabled) return;
  const weights = Object.fromEntries([...$("sliders").querySelectorAll("input")].map((slider) => [slider.name, Number(slider.value)]));
  setNotice("recommend-error");
  if (!Object.values(weights).some(Boolean)) {
    setNotice("recommend-error", "至少將一個面向設為 1 以上。");
    return;
  }
  button.disabled = true;
  $("ranking-status").textContent = "正在依偏好排序…";
  $("listings").replaceChildren();
  try {
    const data = await request("/api/recommendations", { model: select.value, weights, limit: 5 });
    $("listings").replaceChildren(...data.listings.map(listingCard));
    $("ranking-status").textContent = `${modelName[data.model]} · 從 ${data.candidate_count} 間樣本房源選出前 ${data.listings.length} 間`;
  } catch (error) {
    setNotice("recommend-error", error.message);
    $("ranking-status").textContent = "這次排序未完成。";
  } finally {
    button.disabled = false;
  }
}

function sentimentCard(item) {
  const card = element("article", undefined, "sentiment-card");
  const header = element("header");
  header.append(element("h3", aspects[item.aspect]), element("span", item.label, `tag ${item.label.toLowerCase().replace(" ", "-")}`));
  const probabilities = element("ul", undefined, "probabilities");
  Object.entries(item.probabilities).forEach(([label, value]) => {
    const line = element("li");
    const meter = element("meter");
    Object.assign(meter, { min: 0, max: 1, value });
    meter.setAttribute("aria-label", label);
    line.append(element("span", label), meter, element("span", percent(value)));
    probabilities.append(line);
  });
  card.append(header, probabilities);
  return card;
}

async function runAnalysis(event) {
  event.preventDefault();
  const button = $("analysis-form").querySelector("[type=submit]");
  const text = $("review").value.trim();
  if (button.disabled) return;
  setNotice("analysis-error");
  if (!text) {
    setNotice("analysis-error", "請輸入一段英文住宿評論。");
    return;
  }
  button.disabled = true;
  $("sentiments").replaceChildren();
  $("analysis-status").textContent = "正在分析評論。第一次使用模型時需載入權重…";
  try {
    const data = await request("/api/analyze", { model: $("analysis-model").value, text });
    $("sentiments").replaceChildren(...data.aspects.map(sentimentCard));
    $("analysis-status").textContent = `${modelName[data.model]} · ${data.aspects.length} 個面向`;
  } catch (error) {
    setNotice("analysis-error", error.message);
    $("analysis-status").textContent = "這次分析未完成。";
  } finally {
    button.disabled = false;
  }
}

function tableBlock(title, headers, rows, note) {
  const block = element("section", undefined, "panel experiment-block");
  block.append(element("h2", title));
  const wrapper = element("div", undefined, "table-container");
  const table = element("table");
  const heading = table.createTHead().insertRow();
  headers.forEach((label) => {
    const cell = element("th", label);
    cell.scope = "col";
    heading.append(cell);
  });
  const body = table.createTBody();
  rows.forEach(([label, ...values]) => {
    const row = body.insertRow();
    const cell = element("th", label);
    cell.scope = "row";
    row.append(cell, ...values.map((value) => element("td", value)));
  });
  wrapper.append(table);
  block.append(wrapper);
  if (note) block.append(element("p", note, "footnote"));
  return block;
}

const signed = (value, places = 4) => `${value > 0 ? "+" : ""}${value.toFixed(places)}`;
const pValue = (value) => value < 0.001 ? value.toExponential(2) : value.toFixed(3);

function disclosure(label, ...content) {
  const details = element("details", undefined, "experiment-disclosure");
  details.append(element("summary", label), ...content);
  return details;
}

function researchPanel(title, description) {
  const panel = element("section", undefined, "panel research-panel");
  panel.append(element("h2", title), element("p", description, "research-description"));
  return panel;
}

function chartRows(title, rows, { min, max, ticks, format, reference = 0 }) {
  const figure = element("figure", undefined, "stat-chart");
  figure.append(element("figcaption", title));
  const position = (value) => `${100 * (value - min) / (max - min)}%`;
  for (const { label, value, low, high } of rows) {
    const row = element("div", undefined, "chart-row");
    const track = element("div", undefined, "chart-track");
    track.setAttribute("aria-hidden", "true");
    const zero = element("span", undefined, "chart-zero");
    zero.style.left = position(reference);
    track.append(zero);
    if (low !== undefined) {
      const interval = element("span", undefined, "chart-interval");
      interval.style.left = position(low);
      interval.style.width = `${100 * (high - low) / (max - min)}%`;
      const dot = element("span", undefined, "chart-dot");
      dot.style.left = position(value);
      track.append(interval, dot);
    } else {
      const bar = element("span", undefined, value < reference ? "chart-bar negative-bar" : "chart-bar");
      bar.style.left = position(Math.min(reference, value));
      bar.style.width = `${100 * Math.abs(value - reference) / (max - min)}%`;
      track.append(bar);
    }
    const result = element("span", low === undefined ? format(value) : `${format(value)} [${format(low)}, ${format(high)}]`, "chart-value");
    row.append(element("span", label, "chart-label"), track, result);
    figure.append(row);
  }
  const axis = element("div", undefined, "chart-axis");
  const scale = element("div", undefined, "chart-scale");
  for (const tick of ticks) {
    const item = element("span", format(tick));
    item.style.left = position(tick);
    scale.append(item);
  }
  axis.append(scale);
  figure.append(axis);
  return figure;
}

function chartSelect(id, label, options) {
  const field = element("label", label, "chart-control");
  const select = element("select");
  select.id = id;
  for (const [value, name] of options) {
    const option = element("option", name);
    option.value = value;
    select.append(option);
  }
  field.append(select);
  return [field, select];
}

function reviewSections(review, dataset) {
  const methods = ["rating", "tfidf", "bert_frozen", "bert"];
  const modelPair = (row) => `${modelName[row.a]} − ${modelName[row.b]}`;
  const ranking = researchPanel("推薦方法的配對比較",
    `固定 ${dataset.cases} 組旅客需求與人工相關性標註，每組 ${dataset.candidates_per_case} 間候選房源。平均 nDCG 越高，代表排序越接近依人工標註排出的理想順序。`);
  const [kField, kSelect] = chartSelect("ndcg-k", "評估截點", [["5", "nDCG@5"], ["10", "nDCG@10"]]);
  const rankingCharts = element("div", undefined, "research-charts");
  function drawRanking() {
    const k = Number(kSelect.value);
    const test = review.friedman.find((row) => row.k === k);
    const pairwise = review.paired.filter((row) => row.k === k && row.family === "three_models");
    const bars = methods.map((method) => ({
      label: modelName[method], value: review.ranking.find((row) => row.k === k && row.method === method).mean,
    }));
    const intervals = pairwise.map((row) => ({
      label: modelPair(row), value: row.mean_difference, low: row.ci_low, high: row.ci_high,
    }));
    const limit = Math.max(...intervals.flatMap((row) => [Math.abs(row.low), Math.abs(row.high)])) > .1 ? .2 : .1;
    rankingCharts.replaceChildren(
      element("p", `三模型 Friedman 檢定 p = ${pValue(test.p)}。成對比較經 Holm 校正後均未達顯著。`, "research-result"),
      chartRows(`平均 nDCG@${k}`, bars, { min: 0, max: 1, ticks: [0, .5, 1], format: fixed }),
      chartRows("模型平均差與配對 Bootstrap 95% CI", intervals,
        { min: -limit, max: limit, ticks: [-limit, 0, limit], format: (value) => signed(value, 3) }),
    );
  }
  kSelect.addEventListener("change", drawRanking);
  ranking.append(kField, rankingCharts, disclosure("查看配對檢定與 Holm 校正",
    tableBlock("配對檢定結果", ["方法相減", "截點", "比較組別", "平均差", "配對 t 檢定 p", "Holm p"],
      review.paired.map((row) => [
        modelPair(row), `@${row.k}`,
        { planned_primary: "主要（單尾）", three_models: "三模型（雙尾）", rating_secondary: "星等補充（雙尾）" }[row.family],
        signed(row.mean_difference), pValue(row.t_p), pValue(row.holm_p),
      ]), "Bootstrap 區間未做多重比較校正。部分房源在多個案例出現，結果屬探索性分析。")));
  drawRanking();

  const { n, r2, adjusted_r2: adjusted } = review.ols;
  const stars = researchPanel("面向與整體星等的多元迴歸",
    `納入 ${n} 間四面向有足夠證據的房源。OLS 使用 HC3 穩健標準誤。面向分數先標準化，係數以星等為單位。`);
  const starRows = review.stars.map((row) => ({
    label: aspects[row.aspect], value: row.beta, low: row.ci_low, high: row.ci_high,
  }));
  const starLimit = Math.ceil(Math.max(...starRows.flatMap((row) => [Math.abs(row.low), Math.abs(row.high)])) / .05) * .05;
  stars.append(
    element("p", `R² = ${r2.toFixed(3)} · 調整後 R² = ${adjusted.toFixed(3)} · 設施為唯一通過 Holm 校正的面向。`, "research-result"),
    chartRows("迴歸係數與 HC3 95% CI（星）", starRows,
      { min: -starLimit, max: starLimit, ticks: [-starLimit, 0, starLimit], format: (value) => signed(value, 3) }),
    disclosure("查看係數、校正 p 值與 Partial R²",
      tableBlock("星等迴歸細節", ["面向", "係數", "95% CI", "Holm p", "Partial R²"],
        review.stars.map((row) => [aspects[row.aspect], signed(row.beta), `[${signed(row.ci_low)}, ${signed(row.ci_high)}]`,
          pValue(row.holm_p), fixed(row.partial_r2)]), "樣本內關聯，環境與房源條件可能同時影響面向分數及星等。")),
  );

  const ablation = researchPanel("七面向排名消融分析",
    "每次將一個面向的權重設為 0，其餘權重重新正規化。平均絕對名次位移衡量順位變動，Δ nDCG@5 衡量移除後與人工偏好的吻合度變化。");
  const [modelField, modelSelect] = chartSelect("ablation-model", "推薦模型",
    ["bert", "bert_frozen", "tfidf"].map((id) => [id, modelName[id]]));
  const [metricField, metricSelect] = chartSelect("ablation-metric", "衡量指標",
    [["shift", "平均絕對名次位移"], ["delta", "Δ nDCG@5"]]);
  const controls = element("div", undefined, "chart-controls");
  controls.append(modelField, metricField);
  const ablationChart = element("div");
  const shiftLimit = Math.ceil(Math.max(...review.ablation.map((row) => row.mean_rank_shift)) * 2) / 2;
  const deltaLimit = Math.ceil(Math.max(...review.ablation.map((row) => Math.abs(row.mean_ndcg5_delta))) * 100) / 100;
  function drawAblation() {
    const delta = metricSelect.value === "delta";
    const rows = review.ablation.filter((row) => row.model === modelSelect.value).map((row) => ({
      label: aspects[row.aspect], value: delta ? row.mean_ndcg5_delta : row.mean_rank_shift,
    }));
    ablationChart.replaceChildren(chartRows(
      delta ? "移除後的 Δ nDCG@5" : "平均絕對名次位移（名）", rows,
      delta ? { min: -deltaLimit, max: deltaLimit, ticks: [-deltaLimit, 0, deltaLimit], format: signed }
        : { min: 0, max: shiftLimit, ticks: [0, shiftLimit / 2, shiftLimit], format: (value) => value.toFixed(2) },
    ));
  }
  modelSelect.addEventListener("change", drawAblation);
  metricSelect.addEventListener("change", drawAblation);
  ablation.append(controls, ablationChart, disclosure("查看全部模型與面向的消融結果",
    tableBlock("消融分析細節", ["模型／移除面向", "平均位移", "平均 Top 5 替換", "首名更動率", "Δ nDCG@5"],
      review.ablation.map((row) => [
        `${modelName[row.model]}／${aspects[row.aspect]}`, row.mean_rank_shift.toFixed(2), row.mean_top5_replaced.toFixed(2),
        percent(row.top1_change_rate), signed(row.mean_ndcg5_delta),
      ]), "面向影響量依現有偏好權重、候選集與可用的評論證據而變。")));
  drawAblation();
  return [ranking, stars, ablation];
}


let experimentsRequested = false;
async function loadExperiments() {
  experimentsRequested = true;
  try {
    const { classification, ndcg, comparisons, dataset, review } = await request("/api/experiments");
    const modelIds = Object.keys(classification);
    const metrics = modelIds.map((id) => {
      const { test, validation } = classification[id];
      return [modelName[id], fixed(validation.macro_f1_four_way), fixed(test.macro_f1_four_way),
        fixed(test.macro_f1_sentiment_only_classes), fixed(test.mentioned_detection.f1), fixed(test.accuracy)];
    });
    const ndcgIndex = new Map(ndcg.map((row) => [`${row.method}/${row.k}`, row.mean]));
    const ranking = ["rating", "tfidf", "bert_frozen", "bert"].map((id) => [
      modelName[id], fixed(ndcgIndex.get(`${id}/5`)), fixed(ndcgIndex.get(`${id}/10`)),
    ]);
    const pairRows = comparisons.map((row) => [
      `${modelName[row.method_a]} − ${modelName[row.method_b]}`, `@${row.k}`, fixed(row.difference),
      `[${fixed(row.ci_low)}, ${fixed(row.ci_high)}]`, fixed(row.p_value),
    ]);
    const byAspect = Object.keys(aspects).map((aspect) => [
      aspects[aspect], ...modelIds.map((id) => fixed(classification[id].test.by_aspect[aspect].macro_f1_four_way)),
    ]);
    const matrices = modelIds.map((id) => {
      const test = classification[id].test;
      const detail = element("details");
      detail.append(element("summary", modelName[id]));
      detail.append(tableBlock(`${modelName[id]} 混淆矩陣`, ["實際／預測", ...test.confusion_matrix_labels],
        test.confusion_matrix.map((counts, index) => [test.confusion_matrix_labels[index], ...counts])));
      return detail;
    });
    const matrixPanel = element("section", undefined, "panel experiment-block");
    matrixPanel.append(element("h2", "TRABL 測試混淆矩陣"), ...matrices);
    const technical = element("details", undefined, "experiment-disclosure");
    technical.append(element("summary", "查看分類模型與原始評估指標"),
      tableBlock("TRABL 分類表現", ["模型", "驗證 Macro-F1", "測試 Macro-F1", "三情緒 Macro-F1", "提及 F1", "Accuracy"], metrics,
        modelIds.length ? `TRABL 測試包含 ${classification[modelIds[0]].test.n_pairs.toLocaleString()} 組評論／面向配對。Airbnb 句子級人工 Gold 尚待完成。` : ""),
      tableBlock("各面向四分類 Macro-F1", ["面向", ...modelIds.map((id) => modelName[id])], byAspect),
      tableBlock("推薦方法成對比較", ["方法相減", "NDCG", "平均差值", "Bootstrap 95% CI", "Wilcoxon p"], pairRows,
        "微調 BERT 與凍結 BERT 的兩個信賴區間均包含 0。兩兩比較使用相同固定候選池。Wilcoxon p 值供探索性參考。"),
      matrixPanel,
    );
    const overview = review ? reviewSections(review, dataset) : [
      tableBlock("Airbnb 推薦排名", ["方法", "NDCG@5", "NDCG@10"], ranking,
        `評估採 ${dataset.cases} 組需求，每組 ${dataset.candidates_per_case} 間固定候選。`),
    ];
    $("experiment-content").replaceChildren(...overview, technical);
    $("experiment-status").hidden = true;
  } catch (error) {
    $("experiment-status").textContent = `讀取實驗結果失敗。 ${error.message}`;
    experimentsRequested = false;
  }
}

$("recommend-form").addEventListener("submit", runRecommendation);
$("analysis-form").addEventListener("submit", runAnalysis);
$("reset-weights").addEventListener("click", () => {
  [...$("sliders").querySelectorAll("input")].forEach((slider, index) => {
    slider.value = defaults[index];
    slider.dispatchEvent(new Event("input"));
  });
});
$("review").addEventListener("input", () => { $("character-count").textContent = `${$("review").value.length} / 600`; });
$("sample-review").addEventListener("click", () => {
  $("review").value = "The apartment was spotless and a short walk from the MRT. The host responded quickly, but the street was noisy at night.";
  $("review").dispatchEvent(new Event("input"));
  $("review").focus();
});
window.addEventListener("hashchange", showView);
showView();

request("/api/config").then((config) => {
  makeSliders(config.aspects);
  configureModels("recommend-model", config.models, "recommendation");
  configureModels("analysis-model", config.models, "analysis");
  if ($("recommend-model").value) runRecommendation();
  else $("ranking-status").textContent = "目前沒有可用的房源排行。";
}).catch((error) => {
  setNotice("app-error", `無法載入 Demo 設定。 ${error.message}`);
  document.querySelectorAll("form [type=submit]").forEach((button) => { button.disabled = true; });
});
