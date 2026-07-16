/**
 * asl_ext_module.js — ASL POC + Fingerspelling extension module
 *
 * Bundles the ASL 250-word recognition and Fingerspelling A-Z logic into
 * a single import so app.js only touches ~5 lines for integration.
 *
 * To DISABLE the entire module: remove the import + initAslExtModule() call
 * + the single onFrame() call in app.js. Nothing else in app.js needs to
 * change. (Also remove the right column + styles_asl_ext.css link in HTML.)
 *
 * To re-enable: same import + init + onFrame + DOM additions.
 *
 * Public API:
 *   const ext = initAslExtModule({ stateRef });
 *   ext.onFrame(result, video, ts)  ← call inside renderLoop after detectForVideo
 *   await ext.ensureFpDetector()    ← call inside handleStart after ensureLandmarker
 *
 * Side-effects:
 *   - Sets window.fpClear / window.fpBackspace / window.fpInsert / window.setDemoMode
 *     (used by HTML onclick handlers)
 *   - Reads/writes DOM elements: #aslPanel, #aslTopList, #aslPanelMeta,
 *     #fpPanel, #fpCurrent, #fpBuffer, #recognitionOverlayText
 *   - Sets body[data-demo-mode] / body[data-focus]
 *   - Maintains its own asl detector + fp detector instances
 */

import { createAslDetector } from "./asl_detector.js";
import { createFingerspellingDetector } from "./fingerspelling_detector.js";

// ---------- Constants (tunable) ----------
const ASL_CONFIRMED = {
  hello: { emoji: "👋", action: "雙手揮 → hello" },
  bye: { emoji: "✋", action: "單手揮 → bye" },
  yes: { emoji: "👍", action: "拳頭點頭 → yes(SPELL 模式插空白)" },
  drink: { emoji: "🥤", action: "右手 C 形貼嘴 → drink" },
  potty: { emoji: "🚻", action: "T 拳搖 → restroom 場景" },
  where: { emoji: "👉", action: "食指快搖 → where" },
  callonphone: { emoji: "📞", action: "手貼耳(打電話)→ 失物場景" },
  shhh: { emoji: "🤫", action: "食指放嘴 → 切換模式" },
};
// User-facing display alias —— model raw label 跟 demo content 仍用原 label
const DISPLAY_LABEL = {
  potty: "restroom",
};
const pretty = (label) => DISPLAY_LABEL[label] || label;
const ASL_DEMO_WHITELIST = new Set([
  "hello", "bye", "yes", "drink", "shhh",
  "potty", "callonphone", "where",
  "thankyou", "no", "please", "happy", "sad", "mad", "hungry", "sleepy",
  "sick", "cute", "sleep", "dance", "jump", "cry", "smile", "listen", "look",
  "wait", "mom", "dad", "bird", "dog", "cat", "fish",
]);
const ASL_SCENE_TRIGGERS = new Set(["potty", "callonphone", "where"]);
const ASL_SCENE_TRIGGER_CONF = 0.20;
const ASL_CONF_HIGH = 0.10;  // 從 0.15 降到 0.10,提高敏感度
const ASL_LOCK_DURATION_MS = 3000; // 預測 UI 鎖定 3 秒(配合手放下清 buffer + 同 label 不延長,3 秒夠看不會殘留)
const FOCUS_TIMEOUT_MS = 3500;
const HINT_IDLE_CYCLE_MS = 2200;
const HINT_TILES_WORD = ["hello", "bye", "yes", "drink", "listen", "potty", "where", "shhh"];
const HINT_TILES_SPELL = ["spell"];
const DEMO_MODE_WORD = "word";
const DEMO_MODE_SPELL = "spell";
const SWITCH_DEBOUNCE_MS = 3500; // YES toggle: 3.5s 內只能切換一次,避免下一幀又切回去

export function initAslExtModule({ stateRef }) {
  // --- Internal state ---
  let lastSceneTrigger = "";
  let lastStrongPrediction = null;
  let focusMode = "idle";
  let focusUntilMs = 0;
  let idleCycleIdx = 0;
  let idleCycleTimer = null;
  let demoMode = DEMO_MODE_WORD;
  let lastModeSwitchMs = 0;
  let fpEnableAtMs = 0;  // 切到 SPELL 後的 grace period 結束時間,避免 shhh 殘留手勢誤吐 D
  const FP_GRACE_AFTER_SWITCH_MS = 1500;
  let shhhReleasedSinceLastSwitch = true;  // 切換後必須看過一幀 top-1 非 shhh 才能再切

  // 合成輸出(雙模式串接)
  const composedTokens = [];                 // 已 commit 的 token 陣列(WORD label 或 SPELL 完整字串)
  let composedLastAppendMs = 0;              // 同 token 2 秒內不重複 append
  let composedLastWordToken = "";            // 最近 append 的 WORD token,用來 debounce
  let composedFpSnapshot = "";               // SPELL mode 上一輪 fpBuffer 快照,用來判斷有沒有變化
  let aslReleasedSinceLast = true;           // release-based 重複守門:必須看過「不是最後一個 token 的 frame」才能再 append 相同詞

  function renderComposed() {
    const el = document.getElementById("composedText");
    if (!el) return;
    const all = [...composedTokens];
    if (composedFpSnapshot) all.push(composedFpSnapshot);  // SPELL 進行中的 buffer 即時顯示
    // 把字串內所有空白(YES = 空白)顯示成可見的 _ 底線
    const text = all.map((t) => t.replace(/ /g, "_")).join("  ");
    el.textContent = text || "—";
  }
  function composedAppendWord(label) {
    const now = performance.now();
    // 同詞要 release(看過異質 frame)或過 4 秒大空窗才能再加,徹底擋連續比的重複
    if (label === composedLastWordToken && !aslReleasedSinceLast && now - composedLastAppendMs < 4000) return;
    aslPrevLabel = composedLastWordToken;
    composedTokens.push(pretty(label).toUpperCase());
    composedLastWordToken = label;
    composedLastAppendMs = now;
    aslReleasedSinceLast = false;
    renderComposed();
  }
  // WORD 模式 yes → 寫入一個獨立空白 token(render 時會變 _)
  function composedAppendSpace() {
    const now = performance.now();
    if (composedLastWordToken === "__SPACE__" && !aslReleasedSinceLast && now - composedLastAppendMs < 4000) return;
    composedTokens.push(" ");
    composedLastWordToken = "__SPACE__";
    composedLastAppendMs = now;
    aslReleasedSinceLast = false;
    renderComposed();
  }
  function composedFlushSpelledBuffer() {
    // 把 SPELL mode 累積的字串收成一個 token
    const buf = (stateRef.fpDetector?.getBuffer?.() || "").trim();
    if (buf) {
      composedTokens.push(buf);
      stateRef.fpDetector?.clearBuffer?.();
      composedLastWordToken = "";
      composedLastAppendMs = performance.now();
    }
    composedFpSnapshot = "";  // 清 pending,避免下一次 render 又串回舊 buffer
    renderComposed();
  }
  function composedClear() {
    composedTokens.length = 0;
    composedLastWordToken = "";
    aslPrevLabel = "";
    composedFpSnapshot = "";
    stateRef.fpDetector?.clearBuffer?.();
    renderComposed();
  }
  function composedBackspace() {
    // 優先動 SPELL 進行中的字母,否則刪上一個 token
    const fpBuf = composedFpSnapshot;
    if (fpBuf) {
      stateRef.fpDetector?.backspace?.();
      composedFpSnapshot = stateRef.fpDetector?.getBuffer?.() || "";
    } else if (composedTokens.length) {
      composedTokens.pop();
      composedLastWordToken = "";
    }
    renderComposed();
  }
  window.composedClear = composedClear;
  window.composedBackspace = composedBackspace;

  // ---------- Demo mode ----------
  function setDemoMode(mode) {
    const now = performance.now();
    if (mode === demoMode || now - lastModeSwitchMs < SWITCH_DEBOUNCE_MS) return;
    // 從 SPELL 模式離開時,把累積的字串收成一個 composed token
    if (demoMode === DEMO_MODE_SPELL) composedFlushSpelledBuffer();
    demoMode = mode;
    lastModeSwitchMs = now;
    document.body.dataset.demoMode = mode;
    // 切到 SPELL 時設 grace 視窗,避免 shhh 殘留(食指朝上)被當 D
    if (mode === DEMO_MODE_SPELL) {
      fpEnableAtMs = now + FP_GRACE_AFTER_SWITCH_MS;
      // 同步 reset FP 的 stability count,讓殘留 frame 不會累積
      stateRef.fpDetector?.clearBuffer?.();
      composedFpSnapshot = "";
      renderComposed();
    }
    console.log(`[MODE] → ${mode}`);
    document.querySelectorAll(".hint-tile").forEach((t) => t.classList.remove("hint-tile--spotlight"));
  }
  window.setDemoMode = setDemoMode;

  // ---------- Focus management ----------
  function setFocus(mode, spotlightTile = null) {
    const now = performance.now();
    focusMode = mode;
    focusUntilMs = now + FOCUS_TIMEOUT_MS;
    document.body.dataset.focus = mode;
    const fp = document.getElementById("fpPanel");
    const asl = document.getElementById("aslPanel");
    if (fp) fp.classList.toggle("panel--dimmed", mode !== "spelling" && mode !== "idle");
    if (asl) asl.classList.toggle("panel--dimmed", mode !== "word" && mode !== "idle");
    document.querySelectorAll(".hint-tile").forEach((t) => {
      t.classList.toggle(
        "hint-tile--spotlight",
        spotlightTile != null && t.dataset.gesture === spotlightTile
      );
    });
  }

  function ensureIdleCycle() {
    if (idleCycleTimer) return;
    idleCycleTimer = setInterval(() => {
      const now = performance.now();
      if (now > focusUntilMs) {
        focusMode = "idle";
        document.body.dataset.focus = "idle";
        const fp = document.getElementById("fpPanel");
        const asl = document.getElementById("aslPanel");
        if (fp) fp.classList.remove("panel--dimmed");
        if (asl) asl.classList.remove("panel--dimmed");
        const tiles = demoMode === DEMO_MODE_SPELL ? HINT_TILES_SPELL : HINT_TILES_WORD;
        const tile = tiles[idleCycleIdx % tiles.length];
        idleCycleIdx += 1;
        document.querySelectorAll(".hint-tile").forEach((t) => {
          t.classList.toggle("hint-tile--spotlight", t.dataset.gesture === tile);
        });
      }
    }, HINT_IDLE_CYCLE_MS);
  }

  // ---------- ASL panel rendering ----------
  function renderAslIdleHint() {
    return `<li class="asl-empty asl-empty--idle">👇 Try a gesture from the hint card</li>`;
  }
  let aslPrevLabel = "";  // 上一個 commit 過的 ASL token(已寫入 composed 的)
  function renderAslSinglePrediction(p) {
    const confirmed = ASL_CONFIRMED[p.label];
    const conf = p.confidence * 100;
    const isTentative = p.confidence < ASL_CONF_HIGH;
    const classes = [
      "asl-rank-1",
      confirmed ? "asl-confirmed" : "asl-whitelist",
      isTentative ? "asl-tentative" : "asl-strong",
    ].join(" ");
    const emoji = confirmed ? `${confirmed.emoji}&nbsp;` : "";
    const tentTag = isTentative ? ` <span class="asl-tag">tentative</span>` : "";
    const prevChip = aslPrevLabel
      ? `<span class="asl-prev">${pretty(aslPrevLabel).toUpperCase()}</span><span class="asl-arrow">→</span>`
      : "";
    return (
      `<li class="${classes}">` +
      `<span class="asl-label">${prevChip}${emoji}${pretty(p.label)}</span>` +
      `<span class="asl-conf">${conf.toFixed(0)}%${tentTag}</span>` +
      `</li>`
    );
  }
  function updateAslPanelPosting() {
    const list = document.getElementById("aslTopList");
    if (!list) return;
    list.innerHTML = '<li class="asl-pending">🧠 Predicting...</li>';
  }
  function updateAslPanel(data) {
    const list = document.getElementById("aslTopList");
    const meta = document.getElementById("aslPanelMeta");
    if (!list) return;

    const all = data.predictions || [];
    const now = performance.now();
    // DEBUG: top-3 raw 預測印 console,供挑選 mode-switch 手勢時觀察
    if (all.length > 0) {
      console.log("[ASL raw top-3]",
        all.slice(0, 3).map(p => `${p.label}=${(p.confidence * 100).toFixed(0)}%`).join("  "));
    }

    // Scene trigger — overlay write removed; TSL result has priority over recognitionOverlayText
    if (all.length > 0) {
      const top = all[0];
      if (
        ASL_SCENE_TRIGGERS.has(top.label) &&
        top.confidence >= ASL_SCENE_TRIGGER_CONF &&
        top.label !== lastSceneTrigger
      ) {
        lastSceneTrigger = top.label;
        console.log(`[ASL SCENE] triggered '${top.label}' (→${pretty(top.label)}) @ ${(top.confidence * 100).toFixed(0)}%`);
      }
    }

    // Mode switch via gesture — SHHH toggles both directions
    // Release-based:切完後要看過一幀 top-1 非 shhh(代表使用者已經停止那個動作)才能再切
    const topPred = all[0];
    const topIsShhh = topPred && topPred.label === "shhh" && topPred.confidence >= 0.30;
    if (!topIsShhh) {
      shhhReleasedSinceLastSwitch = true;
    } else if (shhhReleasedSinceLastSwitch) {
      setDemoMode(demoMode === DEMO_MODE_WORD ? DEMO_MODE_SPELL : DEMO_MODE_WORD);
      shhhReleasedSinceLastSwitch = false;
    }

    // Strong prediction lock — 同 label 在 lock 期內不延長(避免殘留 frame 一直推遠 lock);
    // 但 lock 已過期後同 label 重新出現視為「手放下又回來」,要重新打 ts。
    const strongHit = all
      .filter((p) => ASL_DEMO_WHITELIST.has(p.label))
      .find((p) => p.confidence >= ASL_CONF_HIGH);
    let displayed = null;
    if (strongHit) {
      const sameLabel = lastStrongPrediction && lastStrongPrediction.label === strongHit.label;
      const expired = !lastStrongPrediction || (now - lastStrongPrediction.ts >= ASL_LOCK_DURATION_MS);
      if (!sameLabel || expired) {
        lastStrongPrediction = { ...strongHit, ts: now };
      }
      displayed = lastStrongPrediction;
    } else if (
      lastStrongPrediction &&
      now - lastStrongPrediction.ts < ASL_LOCK_DURATION_MS
    ) {
      displayed = lastStrongPrediction;
    }

    // release 守門:看 displayed(畫面上的詞),不看 strongHit。
    // displayed 為空 = 完全沒命中,或 displayed 不是上次 commit 的詞 → 算「放手了」
    const displayedLabelForCmp = displayed?.label === "yes" ? "__SPACE__" : displayed?.label;
    if (!displayed || displayedLabelForCmp !== composedLastWordToken) {
      aslReleasedSinceLast = true;
    }

    if (displayed) {
      list.innerHTML = renderAslSinglePrediction(displayed);
      const tileMatch = ASL_CONFIRMED[displayed.label] ? displayed.label : null;
      setFocus("word", tileMatch);
      // 合成輸出規則 — shhh 切換不寫入;yes 在任一模式都當空白(WORD: 推 token;SPELL: 進 fp buffer);其他在 WORD 模式寫成詞
      if (displayed.label === "shhh") {
        // 切換手勢,什麼都不寫
      } else if (displayed.label === "yes") {
        if (demoMode === DEMO_MODE_SPELL) {
          // SPELL 模式:yes-as-space 要 ≥40% 信心(避免倒 K=P 等雜訊被當 yes 低信心觸發);
          // release 守門避免連續比同一姿勢重複觸發
          if (displayed.confidence >= 0.40 && aslReleasedSinceLast) {
            stateRef.fpDetector?.insertChar?.(" ");
            composedFpSnapshot = stateRef.fpDetector?.getBuffer?.() || "";
            composedLastWordToken = "__SPACE__";
            composedLastAppendMs = performance.now();
            aslReleasedSinceLast = false;
            renderComposed();
          }
        } else {
          composedAppendSpace();
        }
      } else if (demoMode === DEMO_MODE_WORD) {
        composedAppendWord(displayed.label);
      }
    } else {
      list.innerHTML = renderAslIdleHint();
      lastStrongPrediction = null;
    }

    if (meta) {
      const stable = displayed
        ? `🔒 locked ${Math.max(0, ASL_LOCK_DURATION_MS - (now - lastStrongPrediction.ts)) / 1000 | 0}s · `
        : `idle · `;
      meta.textContent =
        `${stable}inference ${data.inferenceMs?.toFixed?.(0) ?? "?"} ms · #${data.totalPredictions}`;
    }
  }

  // ---------- FP panel rendering ----------
  let fpPrevLetter = "";  // 上一個 commit 的字母
  function updateFpPanel(data) {
    const cur = document.getElementById("fpCurrent");
    const prev = document.getElementById("fpPrev");
    const buf = document.getElementById("fpBuffer");
    if (cur) {
      if (data.currentLetter) {
        let displayChar = data.currentLetter;
        let prefix = "";
        // YES 手勢 → 空白 → 顯示「yes → _」
        if (data.currentLetter === " ") {
          displayChar = "_";
          prefix = "👍 yes → ";
        }
        const baseTxt = `${prefix}${displayChar} ${(data.currentScore * 100).toFixed(0)}%`;
        const disambigBadge = data.disambiguated && data.currentLetter !== " "
          ? ` <span class="fp-disambig-tag">(${data.rawLetter}→${data.currentLetter})</span>`
          : "";
        cur.innerHTML = baseTxt + disambigBadge;
      } else {
        cur.textContent = "—";
      }
      cur.classList.toggle("fp-current--committed", data.committed);
    }
    // commit 時把這個字母記成 prev
    if (data.committed && data.currentLetter) {
      fpPrevLetter = data.currentLetter;
    }
    if (prev) prev.textContent = fpPrevLetter === " " ? "_" : (fpPrevLetter || "—");
    if (buf) buf.textContent = data.buffer || "";  // 隱藏,但其他地方仍可讀
    if (data.committed || (data.currentLetter && data.currentScore > 0.7)) {
      setFocus("spelling", "spell");
    }
    // SPELL mode 的 buffer 每次變動都同步刷合成輸出
    if (data.buffer !== composedFpSnapshot) {
      composedFpSnapshot = data.buffer || "";
      renderComposed();
    }
  }
  function clearFpBuffer() {
    if (stateRef.fpDetector) stateRef.fpDetector.clearBuffer();
    const buf = document.getElementById("fpBuffer");
    if (buf) buf.textContent = "(start spelling...)";
    composedFpSnapshot = "";
    renderComposed();
  }
  function fpBackspace() {
    if (stateRef.fpDetector) stateRef.fpDetector.backspace();
    const buf = document.getElementById("fpBuffer");
    if (buf) buf.textContent = stateRef.fpDetector?.getBuffer() || "(start spelling...)";
    composedFpSnapshot = stateRef.fpDetector?.getBuffer() || "";
    renderComposed();
  }
  function fpInsert(ch) {
    if (stateRef.fpDetector) stateRef.fpDetector.insertChar(ch);
    composedFpSnapshot = stateRef.fpDetector?.getBuffer() || "";
    renderComposed();
  }
  window.fpClear = clearFpBuffer;
  window.fpBackspace = fpBackspace;
  window.fpInsert = fpInsert;

  // ---------- ASL detector (always created) ----------
  stateRef.aslDetector = createAslDetector({
    onResult: (data) => updateAslPanel(data),
    onError: (err) => console.warn("[ASL] error:", err.message),
    onPosting: () => updateAslPanelPosting(),
  });
  stateRef.fpDetector = null; // lazy

  // ---------- Module boot ----------
  document.body.dataset.demoMode = DEMO_MODE_WORD;
  ensureIdleCycle();

  // ---------- Public API ----------
  return {
    onFrame(result, video, ts) {
      // ASL detector 永遠跑(SPELL mode 也要靠它偵測 SHHH 切換)
      stateRef.aslDetector?.pushFrame(result);
      // FP detector 只在 SPELL mode 跑,且要過了 grace period 才開
      if (demoMode === DEMO_MODE_SPELL && performance.now() >= fpEnableAtMs) {
        stateRef.fpDetector?.processFrame(video, ts);
      }
    },
    async ensureFpDetector() {
      if (stateRef.fpDetector) return;
      stateRef.fpDetector = await createFingerspellingDetector({
        onReady: () => console.log("[FP] ready"),
        onLetter: (data) => updateFpPanel(data),
        onError: (err) => console.warn("[FP]", err),
      });
    },
  };
}
