/* Compare transcripts: character diff that ignores spaces and line breaks. Runs entirely in the browser. */
(() => {
  "use strict";

  const $ = (id) => document.getElementById(id);
  const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
  const MAX_EDITS = 4000;     // Myers diff keeps O(D^2) memory; past this the texts are too different to align usefully
  const CONTEXT = 30;         // characters kept on each side when collapsing an equal run

  const items = [];           // {id, name, raw}
  let refId = null, nextId = 1, timer;

  // ------------------------------------------------------------------ views (top tabs)
  function showView(name) {
    document.querySelectorAll(".view-tab").forEach((t) => {
      const on = t.dataset.view === name;
      t.classList.toggle("active", on); t.setAttribute("aria-selected", String(on));
    });
    document.querySelectorAll("[data-view-pane]").forEach((p) => (p.hidden = p.dataset.viewPane !== name));
  }
  document.querySelectorAll(".view-tab").forEach((t) => t.addEventListener("click", () => {
    showView(t.dataset.view);
    history.replaceState(null, "", t.dataset.view === "asr" ? location.pathname : `#${t.dataset.view}`);
  }));
  if (location.hash === "#compare") showView("compare");

  // ------------------------------------------------------------------ reading files
  /** Text of a transcript file: .json uses its "text", .srt/.vtt drop cue numbers and timestamps. */
  function extractText(name, raw) {
    const ext = name.toLowerCase().split(".").pop();
    if (ext === "json") {
      try {
        const j = JSON.parse(raw);
        if (typeof j === "string") return j;
        if (j && typeof j.text === "string") return j.text;
        const segs = Array.isArray(j) ? j : (j && (j.segments || j.chunks || j.syllables));
        if (Array.isArray(segs)) return segs.map((s) => (s && typeof s.text === "string" ? s.text : "")).join("");
      } catch { /* not JSON after all: compare it as plain text */ }
      return raw;
    }
    if (ext === "srt" || ext === "vtt") {
      const out = [];
      let skipBlock = false;
      for (const line of raw.split(/\r?\n/)) {
        const t = line.trim();
        if (!t) { skipBlock = false; continue; }
        if (skipBlock) continue;
        if (/^WEBVTT/.test(t) || /^(NOTE|STYLE|REGION)\b/.test(t)) { skipBlock = true; continue; }
        if (/-->/.test(t) || /^\d+$/.test(t)) continue;
        out.push(t.replace(/<[^>]+>/g, ""));
      }
      return out.join("\n");
    }
    return raw;
  }

  async function addFiles(files) {
    for (const f of files) {
      try { add(f.name, extractText(f.name, await f.text())); }
      catch { toast(`อ่านไฟล์ ${f.name} ไม่ได้`); }
    }
  }
  function add(name, raw) {
    const id = nextId++;
    items.push({ id, name, raw });
    if (refId === null) refId = id;
    renderList(); schedule();
  }

  function toast(msg) {
    const t = $("toast");
    t.textContent = msg; t.hidden = false;
    clearTimeout(toast._t); toast._t = setTimeout(() => (t.hidden = true), 2600);
  }

  // ------------------------------------------------------------------ normalising
  const WS = /[\s\u200b\u200c\u200d\u2060\ufeff]+/gu;
  const PUNCT = /[\p{P}\p{S}]+/gu;
  function normalize(raw) {
    let s = raw.normalize("NFC").replace(/\u0e4d\u0e32/g, "\u0e33");   // ํ + า is the same as ำ
    const num = $("cmpNum").value, TN = window.ThaiNumbers;
    if (num === "words") s = TN.digitsToWords(s);              // before removing spaces, so "12 34" stays two numbers
    s = s.replace(WS, "");
    if (num === "digits") s = TN.wordsToDigits(TN.toArabic(s).replace(/(\d),(?=\d{3})/g, "$1"));   // after, so "สาม ร้อย" joins
    if ($("cmpPunct").checked) s = s.replace(PUNCT, "");
    if ($("cmpCase").checked) s = s.toLowerCase();
    return Array.from(s);       // code points, so surrogate pairs stay whole
  }

  // ------------------------------------------------------------------ diff
  /** Myers O(ND) diff of two code-point arrays -> [{t:"="|"-"|"+", s}] or null if more than MAX_EDITS edits. */
  function diff(a, b) {
    let p = 0;
    while (p < a.length && p < b.length && a[p] === b[p]) p++;
    let s = 0;
    while (s < a.length - p && s < b.length - p && a[a.length - 1 - s] === b[b.length - 1 - s]) s++;
    const A = a.slice(p, a.length - s), B = b.slice(p, b.length - s), N = A.length, M = B.length;

    const ops = [];             // built backwards, one entry per character
    if (N + M > 0) {
      const max = Math.min(N + M, MAX_EDITS), off = max + 1;
      const V = new Int32Array(2 * max + 3);
      const trace = [];
      let D = -1;
      outer: for (let d = 0; d <= max; d++) {
        for (let k = -d; k <= d; k += 2) {
          let x = (k === -d || (k !== d && V[off + k - 1] < V[off + k + 1])) ? V[off + k + 1] : V[off + k - 1] + 1;
          let y = x - k;
          while (x < N && y < M && A[x] === B[y]) { x++; y++; }
          V[off + k] = x;
          if (x >= N && y >= M) { trace.push(V.slice(off - d, off + d + 1)); D = d; break outer; }
        }
        trace.push(V.slice(off - d, off + d + 1));
      }
      if (D < 0) return null;
      let x = N, y = M;
      for (let d = D; d > 0; d--) {
        const prev = trace[d - 1], at = (k) => prev[k + d - 1];
        const k = x - y;
        const down = k === -d || (k !== d && at(k - 1) < at(k + 1));
        const pk = down ? k + 1 : k - 1, px = at(pk), py = px - pk;
        while (x > px && y > py) { ops.push(["=", A[--x]]); y--; }
        if (down) ops.push(["+", B[--y]]); else ops.push(["-", A[--x]]);
      }
      while (x > 0) { ops.push(["=", A[--x]]); y--; }
    }
    const segs = [];
    const put = (t, ch) => {
      const last = segs[segs.length - 1];
      if (last && last.t === t) last.s += ch; else segs.push({ t, s: ch });
    };
    if (p) put("=", a.slice(0, p).join(""));
    for (let i = ops.length - 1; i >= 0; i--) put(ops[i][0], ops[i][1]);
    if (s) put("=", a.slice(a.length - s).join(""));
    return segs;
  }

  const MAX_CELLS = 40e6;     // banded Levenshtein table size limit (bytes of direction data)

  /** Minimum-edit (Levenshtein) alignment as diff segments, so CER counts substitutions exactly.
   *  The Myers result bounds the distance, which bounds the band of the DP table.
   *  Returns {segs, exact}; segs is null when the texts are too different. */
  function align(a, b) {
    const rough = diff(a, b);
    if (!rough) return { segs: null, exact: false };
    const k = score(rough, a.length, b.length).edits;
    if (!k) return { segs: rough, exact: true };
    let p = 0;
    while (p < a.length && p < b.length && a[p] === b[p]) p++;
    let s = 0;
    while (s < a.length - p && s < b.length - p && a[a.length - 1 - s] === b[b.length - 1 - s]) s++;
    const A = a.slice(p, a.length - s), B = b.slice(p, b.length - s), N = A.length, M = B.length;
    const W = 2 * k + 1;
    if ((N + 1) * W > MAX_CELLS) return { segs: rough, exact: false };

    // dir: 1 = diagonal (match or substitution), 2 = up (deletion from A), 3 = left (insertion from B)
    const dir = new Uint8Array((N + 1) * W), INF = 1 << 30;
    let prev = new Int32Array(W).fill(INF), cur = new Int32Array(W).fill(INF);
    for (let j = 0; j <= Math.min(M, k); j++) { prev[j + k] = j; dir[j + k] = 3; }
    for (let i = 1; i <= N; i++) {
      cur.fill(INF);
      const lo = Math.max(0, i - k), hi = Math.min(M, i + k), row = i * W;
      for (let j = lo; j <= hi; j++) {
        const x = j - i + k;
        let best = INF, d = 0;
        if (j > 0) { best = prev[x] + (A[i - 1] === B[j - 1] ? 0 : 1); d = 1; }
        if (x + 1 < W && prev[x + 1] + 1 < best) { best = prev[x + 1] + 1; d = 2; }
        if (j > 0 && x > 0 && cur[x - 1] + 1 < best) { best = cur[x - 1] + 1; d = 3; }
        cur[x] = best; dir[row + x] = d;
      }
      [prev, cur] = [cur, prev];
    }
    const ops = [];
    for (let i = N, j = M; i > 0 || j > 0;) {
      const d = i === 0 ? 3 : dir[i * W + (j - i + k)];
      if (d === 1) { i--; j--; if (A[i] === B[j]) ops.push(["=", A[i]]); else { ops.push(["+", B[j]]); ops.push(["-", A[i]]); } }
      else if (d === 2) ops.push(["-", A[--i]]);
      else ops.push(["+", B[--j]]);
    }
    const segs = [];
    const put = (t, ch) => {
      const last = segs[segs.length - 1];
      if (last && last.t === t) last.s += ch; else segs.push({ t, s: ch });
    };
    if (p) put("=", a.slice(0, p).join(""));
    // a run of mixed -/+ reads better as all deletions then all insertions
    for (let i = ops.length - 1; i >= 0;) {
      if (ops[i][0] === "=") { put("=", ops[i][1]); i--; continue; }
      let del = "", ins = "";
      for (; i >= 0 && ops[i][0] !== "="; i--) { if (ops[i][0] === "-") del += ops[i][1]; else ins += ops[i][1]; }
      if (del) put("-", del);
      if (ins) put("+", ins);
    }
    if (s) put("=", a.slice(a.length - s).join(""));
    return { segs, exact: true };
  }

  /** Edit counts from a diff: a run of deletions next to insertions counts as substitutions first. */
  function score(segs, refLen, hypLen) {
    let same = 0, sub = 0, del = 0, ins = 0, dl = 0, il = 0;
    const flush = () => { const m = Math.min(dl, il); sub += m; del += dl - m; ins += il - m; dl = il = 0; };
    for (const g of segs) {
      const n = Array.from(g.s).length;
      if (g.t === "=") { flush(); same += n; } else if (g.t === "-") dl += n; else il += n;
    }
    flush();
    const edits = sub + del + ins;
    return {
      same, sub, del, ins, edits,
      cer: refLen ? edits / refLen : (hypLen ? 1 : 0),
      sim: refLen + hypLen ? (2 * same) / (refLen + hypLen) : 1,
    };
  }

  // ------------------------------------------------------------------ rendering
  const pct = (x) => `${(x * 100).toFixed(x >= 0.9995 || x === 0 ? 0 : 1)}%`;

  function renderList() {
    const list = $("cmpList");
    if (!items.length) { list.innerHTML = ""; return; }
    list.innerHTML = items.map((it) => {
      const n = normalize(it.raw).length;
      return `<div class="cmp-item${it.id === refId ? " ref" : ""}">
        <label class="cmp-ref" title="ใช้เป็นต้นฉบับ"><input type="radio" name="cmpRef" value="${it.id}"${it.id === refId ? " checked" : ""}> ต้นฉบับ</label>
        <span class="cmp-name" title="${esc(it.name)}">${esc(it.name)}</span>
        <span class="muted">${n.toLocaleString()} ตัวอักษร</span>
        <button class="cmp-del" data-id="${it.id}" aria-label="เอา ${esc(it.name)} ออก">×</button>
      </div>`;
    }).join("");
  }

  function renderDiff(segs) {
    const collapse = $("cmpCollapse").checked;
    return segs.map((g, i) => {
      if (g.t === "-") return `<del>${esc(g.s)}</del>`;
      if (g.t === "+") return `<ins>${esc(g.s)}</ins>`;
      const chars = Array.from(g.s);
      const head = i === 0 ? 0 : CONTEXT, tail = i === segs.length - 1 ? 0 : CONTEXT;
      if (!collapse || chars.length <= head + tail + 20) return esc(g.s);
      const hidden = chars.length - head - tail;
      return esc(chars.slice(0, head).join("")) +
        `<span class="cmp-gap">… เหมือนกัน ${hidden.toLocaleString()} ตัวอักษร …</span>` +
        esc(chars.slice(chars.length - tail).join(""));
    }).join("");
  }

  function schedule() {
    clearTimeout(timer);
    timer = setTimeout(compare, 30);
  }

  function compare() {
    const out = $("cmpResult");
    if (items.length < 2) {
      out.className = "result-text empty";
      out.textContent = "เพิ่มอย่างน้อย 2 ไฟล์ แล้วเลือกว่าไฟล์ไหนเป็นต้นฉบับ";
      return;
    }
    const norm = new Map(items.map((it) => [it.id, normalize(it.raw)]));
    const ref = items.find((it) => it.id === refId) || items[0];
    const R = norm.get(ref.id);
    const others = items.filter((it) => it !== ref);

    const rows = others.map((it) => {
      const H = norm.get(it.id), { segs, exact } = align(R, H);
      return { it, segs, exact, st: segs && score(segs, R.length, H.length) };
    });

    let html = `<table class="cmp-table"><thead><tr>
      <th>ไฟล์</th><th>ตัวอักษร</th><th title="2 × ตัวที่ตรงกัน ÷ (ความยาวทั้งสองไฟล์)">ตรงกัน</th>
      <th title="(แทนที่ + ขาด + เกิน) ÷ ความยาวต้นฉบับ">CER</th><th>แทนที่</th><th>ขาด</th><th>เกิน</th></tr></thead><tbody>
      <tr class="ref"><td>${esc(ref.name)} <span class="muted">(ต้นฉบับ)</span></td><td>${R.length.toLocaleString()}</td><td colspan="5"></td></tr>`;
    for (const { it, st, exact } of rows) {
      const n = norm.get(it.id).length.toLocaleString(), approx = exact ? "" : '<span title="ข้อความยาวและต่างกันมาก จึงนับแบบประมาณ (อาจสูงกว่าจริงเล็กน้อย)">≈</span>';
      html += st
        ? `<tr><td>${esc(it.name)}</td><td>${n}</td><td><b>${pct(st.sim)}</b></td><td>${approx}${pct(st.cer)}</td>
            <td>${st.sub.toLocaleString()}</td><td>${st.del.toLocaleString()}</td><td>${st.ins.toLocaleString()}</td></tr>`
        : `<tr><td>${esc(it.name)}</td><td>${n}</td><td colspan="5" class="muted">ต่างกันเกิน ${MAX_EDITS.toLocaleString()} ตัวอักษร เทียบไม่ได้</td></tr>`;
    }
    html += "</tbody></table>";

    if (items.length > 2) html += matrix(norm);

    for (const { it, segs, st } of rows) {
      html += `<div class="cmp-diff"><div class="cmp-diff-head"><b>${esc(it.name)}</b>
        <span class="muted">เทียบกับ ${esc(ref.name)}${st ? ` · ตรงกัน ${pct(st.sim)} · ต่าง ${st.edits.toLocaleString()} จุด` : ""}</span></div>
        <div class="cmp-diff-body">${segs ? (st.edits ? renderDiff(segs) : '<span class="muted">เหมือนกันทุกตัวอักษร</span>') : '<span class="muted">ต่างกันมากเกินไป</span>'}</div></div>`;
    }
    out.className = "cmp-out";
    out.innerHTML = html;
  }

  /** Similarity of every pair, for three or more files. */
  function matrix(norm) {
    const sims = new Map();
    for (let i = 0; i < items.length; i++) {
      for (let j = i + 1; j < items.length; j++) {
        const a = norm.get(items[i].id), b = norm.get(items[j].id), { segs } = align(a, b);
        sims.set(`${i},${j}`, segs ? score(segs, a.length, b.length).sim : null);
      }
    }
    const cell = (i, j) => {
      if (i === j) return '<td class="cmp-self">—</td>';
      const v = sims.get(i < j ? `${i},${j}` : `${j},${i}`);
      if (v === null) return '<td class="muted">n/a</td>';
      return `<td style="--s:${v.toFixed(3)}" class="cmp-heat">${pct(v)}</td>`;
    };
    let h = `<h3 class="cmp-sub">ความตรงกันทุกคู่</h3><div class="cmp-scroll"><table class="cmp-table cmp-matrix"><thead><tr><th></th>`;
    h += items.map((it, i) => `<th title="${esc(it.name)}">${i + 1}</th>`).join("") + "</tr></thead><tbody>";
    items.forEach((it, i) => {
      h += `<tr><th title="${esc(it.name)}">${i + 1}. ${esc(it.name)}</th>${items.map((_, j) => cell(i, j)).join("")}</tr>`;
    });
    return h + "</tbody></table></div>";
  }

  // ------------------------------------------------------------------ events
  const drop = $("cmpDrop");
  $("cmpFiles").addEventListener("change", (e) => { addFiles([...e.target.files]); e.target.value = ""; });
  ["dragenter", "dragover"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.add("over"); }));
  ["dragleave", "drop"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.remove("over"); }));
  drop.addEventListener("drop", (e) => addFiles([...e.dataTransfer.files]));

  $("cmpAddResult").addEventListener("click", () => {
    const r = window.asrLastResult && window.asrLastResult();
    if (!r || !r.text) return toast("ยังไม่มีผลถอดเสียง — ถอดเสียงในหน้า \"ถอดเสียง\" ก่อน");
    const model = (r.model && r.model.model_id) || document.getElementById("modelName")?.textContent || "";
    add(`ผลถอดเสียง${model && model !== "—" ? ` (${model})` : ""}`, r.text);
  });

  $("cmpPasteAdd").addEventListener("click", () => {
    const text = $("cmpPasteText").value;
    if (!text.trim()) return toast("ยังไม่ได้วางข้อความ");
    add($("cmpPasteName").value.trim() || `ข้อความ ${nextId}`, text);
    $("cmpPasteText").value = ""; $("cmpPasteName").value = "";
    $("cmpPasteBox").open = false;
  });

  $("cmpList").addEventListener("change", (e) => {
    if (e.target.name === "cmpRef") { refId = Number(e.target.value); renderList(); schedule(); }
  });
  $("cmpList").addEventListener("click", (e) => {
    const b = e.target.closest(".cmp-del");
    if (!b) return;
    const i = items.findIndex((it) => it.id === Number(b.dataset.id));
    if (i >= 0) items.splice(i, 1);
    if (!items.some((it) => it.id === refId)) refId = items.length ? items[0].id : null;
    renderList(); schedule();
  });
  $("cmpClear").addEventListener("click", () => { items.length = 0; refId = null; renderList(); schedule(); });
  ["cmpCase", "cmpPunct", "cmpNum"].forEach((id) => $(id).addEventListener("change", () => { renderList(); schedule(); }));
  $("cmpCollapse").addEventListener("change", schedule);

  window.asrCompare = { diff, align, score, normalize, extractText };   // for testing from the console
})();
