/* Thai numbers: digits <-> spoken words ("123" <-> "หนึ่งร้อยยี่สิบสาม"). Exposed as window.ThaiNumbers. */
(() => {
  "use strict";

  const DIGIT = ["ศูนย์", "หนึ่ง", "สอง", "สาม", "สี่", "ห้า", "หก", "เจ็ด", "แปด", "เก้า"];
  const PLACE = ["", "สิบ", "ร้อย", "พัน", "หมื่น", "แสน"];
  const THAI_DIGITS = /[๐-๙]/g;
  const toArabic = (s) => s.replace(THAI_DIGITS, (c) => String(c.charCodeAt(0) - 0x0e50));

  // ------------------------------------------------------------------ digits -> words
  /** Up to six digits, no leading zeros needed. */
  function group(s) {
    let out = "";
    const n = s.length;
    for (let i = 0; i < n; i++) {
      const d = +s[i], p = n - 1 - i;
      if (!d) continue;
      if (p === 1) out += d === 1 ? "สิบ" : d === 2 ? "ยี่สิบ" : DIGIT[d] + "สิบ";
      else if (p === 0) out += d === 1 && /[1-9]/.test(s.slice(0, -1)) ? "เอ็ด" : DIGIT[d];
      else out += DIGIT[d] + PLACE[p];
    }
    return out;
  }

  /** Integer string -> Thai words. "0..." with a leading zero (phone numbers, codes) is read digit by digit. */
  function intToWords(s) {
    if (s.length > 1 && s[0] === "0") return [...s].map((c) => DIGIT[+c]).join("");
    s = s.replace(/^0+/, "");
    if (!s) return DIGIT[0];
    if (s.length <= 6) return group(s);
    const hi = s.slice(0, -6), lo = s.slice(-6).replace(/^0+/, "");
    return intToWords(hi) + "ล้าน" + (lo ? group(lo) : "");
  }

  function numberToWords(str) {
    const [int, frac] = toArabic(str).replace(/,/g, "").split(".");
    return intToWords(int) + (frac ? "จุด" + [...frac].map((c) => DIGIT[+c]).join("") : "");
  }

  /** Replace every number in the text: 1,250.5 -> หนึ่งพันสองร้อยห้าสิบจุดห้า */
  const NUM_RE = /[0-9๐-๙]{1,3}(?:,[0-9๐-๙]{3})+(?:\.[0-9๐-๙]+)?|[0-9๐-๙]+(?:\.[0-9๐-๙]+)?/g;
  const digitsToWords = (text) => text.replace(NUM_RE, numberToWords);

  // ------------------------------------------------------------------ words -> digits
  const WORDS = [
    ...DIGIT.map((w, v) => [w, "d", v]),
    ["เอ็ด", "ed", 1], ["ยี่", "yi", 2],
    ["สิบ", "m", 10], ["ร้อย", "m", 100], ["พัน", "m", 1000], ["หมื่น", "m", 10000], ["แสน", "m", 100000],
    ["ล้าน", "million", 0], ["จุด", "point", 0],
  ].sort((a, b) => b[0].length - a[0].length);
  // a match is not a whole word if a vowel/tone mark follows it (สาม|ี = สามี) or a leading vowel precedes it
  const CONTINUES = /[\u0e30-\u0e3a\u0e47-\u0e4e]/;
  const LEADING = /[\u0e40-\u0e44]/;
  // common words that begin with a number word but are not numbers
  const NOT_NUMBERS = ["เก้าอี้", "ห้าม", "หกล้ม", "พันธ", "พันธุ", "ร้อยเอ็ด", "ล้านนา", "สิบทิศ", "แสนสาหัส"];

  /** Number words starting at text[i]: [{t, v, end}] up to the first non-number word. */
  function tokensAt(text, i) {
    const toks = [];
    let pos = i;
    for (;;) {
      if (pos === i && i > 0 && LEADING.test(text[i - 1])) break;
      if (NOT_NUMBERS.some((x) => text.startsWith(x, pos))) break;
      const w = WORDS.find(([s]) => text.startsWith(s, pos) && !CONTINUES.test(text[pos + s.length] || ""));
      if (!w) break;
      pos += w[0].length;
      toks.push({ t: w[1], v: w[2], end: pos });
    }
    return toks;
  }

  /** Longest valid number at the start of toks -> {value (string), used (token count)} or null. */
  function parse(toks) {
    // a run of two or more plain digits that no place word follows is read digit by digit (ศูนย์แปดหนึ่ง -> 081)
    let run = 0;
    while (run < toks.length && toks[run].t === "d") run++;
    if (run >= 2 && !(toks[run] && (toks[run].t === "m" || toks[run].t === "million"))) {
      return { value: toks.slice(0, run).map((x) => x.v).join(""), used: run };
    }

    let total = 0n, grp = 0n, pending = null, last = Infinity, best = null;
    const value = () => total + grp + BigInt(pending ?? 0);
    for (let k = 0; k < toks.length; k++) {
      const { t, v } = toks[k];
      if (t === "d") {
        if (pending !== null) break;
        pending = v;
      } else if (t === "yi") {
        if (pending !== null || last <= 10 || toks[k + 1]?.t !== "m" || toks[k + 1].v !== 10) break;
        pending = 2; continue;                       // only valid as ยี่สิบ: no number ends here
      } else if (t === "ed") {
        if (pending !== null || last === Infinity) break;
        pending = 1;
      } else if (t === "m") {
        if (v >= last) break;
        grp += BigInt((pending ?? 1) * v); pending = null; last = v;
      } else if (t === "million") {
        if (k === 0) break;
        grp += BigInt(pending ?? 0); pending = null;
        total = grp === 0n ? total * 1000000n : (total + grp) * 1000000n;
        grp = 0n; last = Infinity;
      } else if (t === "point") {
        if (k === 0) break;
        let j = k + 1, frac = "";
        while (j < toks.length && toks[j].t === "d") frac += toks[j++].v;
        if (frac) best = { value: `${value()}.${frac}`, used: j };
        break;
      }
      best = { value: String(value()), used: k + 1 };
    }
    return best;
  }

  /** Replace spoken Thai numbers with digits: หนึ่งร้อยยี่สิบสาม -> 123 */
  function wordsToDigits(text) {
    let out = "", i = 0;
    while (i < text.length) {
      const toks = tokensAt(text, i), num = toks.length ? parse(toks) : null;
      if (num) { out += num.value; i = toks[num.used - 1].end; }
      else out += text[i++];
    }
    return out;
  }

  window.ThaiNumbers = { digitsToWords, wordsToDigits, numberToWords, toArabic };
})();
