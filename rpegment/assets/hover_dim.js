(() => {
    const GRAPH_SELECTOR = "#image-analysis .js-plotly-plot";
    const READOUT_ID = "analysis-hover-info";
    const CANVAS_CLASS = "rpe-hover-dim-canvas";
    const HOVER_DWELL_MS = 120;
    const LEAVE_GRACE_MS = 220;
    const FADE_IN_MS = 300;
    const FADE_OUT_MS = 240;
    const REDUCED_MOTION =
        typeof window.matchMedia === "function" &&
        window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    const IS_LITTLE_ENDIAN =
        new Uint8Array(new Uint32Array([0x01020304]).buffer)[0] === 0x04;
    const DIM_RGBA32 = IS_LITTLE_ENDIAN ? 0xaeffffff : 0xffffffae;

    function updateReadout(lbl, col, dataY, state) {
        const el = document.getElementById(READOUT_ID);
        if (!el) return;

        if (lbl > 0) {
            const val = (state.cellValues && state.cellValues[String(lbl)]) || "—";
            const metricLabel = state.metricLabel || "Value";
            el.textContent = `Cell #${lbl} · ${metricLabel}: ${val} · (${col}, ${dataY})`;
            el.className = "hover-readout hover-readout--active";
        } else {
            el.textContent = "Hover a cell to inspect";
            el.className = "hover-readout hover-readout--idle";
        }
    }

    function ensureOverlayCanvas(gd) {
        const svgContainer = gd.querySelector(".svg-container");
        if (!svgContainer) return null;

        let canvas = svgContainer.querySelector(`.${CANVAS_CLASS}`);
        if (!canvas) {
            canvas = document.createElement("canvas");
            canvas.className = CANVAS_CLASS;
            canvas.style.position = "absolute";
            canvas.style.pointerEvents = "none";
            canvas.style.opacity = "0";
            canvas.style.transition = REDUCED_MOTION
                ? "none"
                : `opacity ${FADE_IN_MS}ms ease`;
            const svgs = svgContainer.querySelectorAll("svg.main-svg");
            if (svgs.length > 1) {
                svgContainer.insertBefore(canvas, svgs[1]);
            } else {
                svgContainer.appendChild(canvas);
            }
        }
        return canvas;
    }

    function syncCanvasBounds(gd, canvas) {
        const svgContainer = gd.querySelector(".svg-container");
        const dragLayer = gd.querySelector(".nsewdrag");
        if (!svgContainer || !dragLayer || !canvas) return false;

        const containerRect = svgContainer.getBoundingClientRect();
        const dragRect = dragLayer.getBoundingClientRect();
        if (dragRect.width <= 0 || dragRect.height <= 0) return false;

        const left = dragRect.left - containerRect.left;
        const top = dragRect.top - containerRect.top;
        canvas.style.left = `${left}px`;
        canvas.style.top = `${top}px`;
        canvas.style.width = `${dragRect.width}px`;
        canvas.style.height = `${dragRect.height}px`;

        const targetW = Math.max(1, Math.round(dragRect.width));
        const targetH = Math.max(1, Math.round(dragRect.height));
        if (canvas.width !== targetW || canvas.height !== targetH) {
            canvas.width = targetW;
            canvas.height = targetH;
        }
        return true;
    }

    function clearTimer(state, key) {
        if (state[key] !== null) {
            window.clearTimeout(state[key]);
            state[key] = null;
        }
    }

    function clearAllTimers(state) {
        clearTimer(state, "dwellTimer");
        clearTimer(state, "leaveTimer");
        clearTimer(state, "clearTimer");
    }

    function fadeOutDimming(gd, state, immediate = false) {
        clearAllTimers(state);
        state.isDimmed = false;
        state.activeLabel = 0;
        state.pendingLabel = 0;
        updateReadout(0, 0, 0, state);

        const canvas = gd.querySelector(`.svg-container .${CANVAS_CLASS}`);
        if (!canvas) return;

        const wipe = () => {
            if (state.isDimmed) return;
            const ctx = canvas.getContext("2d");
            if (ctx) ctx.clearRect(0, 0, canvas.width, canvas.height);
        };

        if (immediate || REDUCED_MOTION) {
            canvas.style.opacity = "0";
            wipe();
            return;
        }

        canvas.style.transition = `opacity ${FADE_OUT_MS}ms ease`;
        canvas.style.opacity = "0";
        state.clearTimer = window.setTimeout(() => {
            state.clearTimer = null;
            wipe();
        }, FADE_OUT_MS + 20);
    }

    function scheduleLeave(gd, state) {
        clearTimer(state, "dwellTimer");
        state.pendingLabel = 0;
        if (state.leaveTimer !== null) return;
        if (!state.isDimmed && state.activeLabel === 0) {
            updateReadout(0, 0, 0, state);
            return;
        }

        state.leaveTimer = window.setTimeout(() => {
            state.leaveTimer = null;
            fadeOutDimming(gd, state, false);
        }, LEAVE_GRACE_MS);
    }

    function decodeLabelMap(state, meta) {
        state.metricLabel = (meta && meta.metricLabel) || "Value";
        state.cellValues = (meta && meta.cellValues) || {};

        const uri = meta && meta.labelMapUri;
        if (!uri) {
            state.uri = null;
            state.ready = false;
            state.labelGrid = null;
            return;
        }
        if (state.uri === uri) return;

        state.uri = uri;
        state.ready = false;
        state.isDimmed = false;
        state.activeLabel = 0;
        state.pendingLabel = 0;

        const img = new Image();
        img.onload = () => {
            if (state.uri !== uri) return;
            const w = img.naturalWidth || meta.width;
            const h = img.naturalHeight || meta.height;
            if (!w || !h) return;

            const decoderCanvas = document.createElement("canvas");
            decoderCanvas.width = w;
            decoderCanvas.height = h;
            const dctx = decoderCanvas.getContext("2d", { willReadFrequently: true });
            if (!dctx) return;
            dctx.drawImage(img, 0, 0);
            const rawData = dctx.getImageData(0, 0, w, h).data;

            const total = w * h;
            const labelGrid = new Uint16Array(total);
            for (let i = 0, j = 0; i < total; i++, j += 4) {
                labelGrid[i] = (rawData[j] << 8) | rawData[j + 1];
            }

            const veilCanvas = document.createElement("canvas");
            veilCanvas.width = w;
            veilCanvas.height = h;
            const veilCtx = veilCanvas.getContext("2d");
            if (!veilCtx) return;
            const veilImgData = veilCtx.createImageData(w, h);
            const veilBuf32 = new Uint32Array(veilImgData.data.buffer);

            state.width = w;
            state.height = h;
            state.labelGrid = labelGrid;
            state.veilCanvas = veilCanvas;
            state.veilCtx = veilCtx;
            state.veilImgData = veilImgData;
            state.veilBuf32 = veilBuf32;
            state.ready = true;
        };
        img.src = uri;
    }

    function renderMaskPixels(gd, state, targetLabel) {
        if (!state.ready || !state.labelGrid) return null;
        const canvas = ensureOverlayCanvas(gd);
        if (!canvas || !syncCanvasBounds(gd, canvas)) return null;

        clearTimer(state, "clearTimer");

        const { labelGrid, veilBuf32, veilCtx, veilImgData, veilCanvas, width, height } = state;
        const total = labelGrid.length;
        for (let i = 0; i < total; i++) {
            const lbl = labelGrid[i];
            veilBuf32[i] = lbl !== 0 && lbl !== targetLabel ? DIM_RGBA32 : 0;
        }
        veilCtx.putImageData(veilImgData, 0, 0);

        const xaxis = gd._fullLayout && gd._fullLayout.xaxis;
        const yaxis = gd._fullLayout && gd._fullLayout.yaxis;
        const x0 = xaxis && xaxis.range ? Number(xaxis.range[0]) : -0.5;
        const x1 = xaxis && xaxis.range ? Number(xaxis.range[1]) : width - 0.5;
        const y0 = yaxis && yaxis.range ? Number(yaxis.range[0]) : -0.5;
        const y1 = yaxis && yaxis.range ? Number(yaxis.range[1]) : height - 0.5;

        const sx = x0 + 0.5;
        const sw = x1 - x0;
        const sy = height - 0.5 - y1;
        const sh = y1 - y0;

        const octx = canvas.getContext("2d");
        if (!octx) return null;
        octx.clearRect(0, 0, canvas.width, canvas.height);
        octx.imageSmoothingEnabled = false;
        octx.drawImage(veilCanvas, sx, sy, sw, sh, 0, 0, canvas.width, canvas.height);
        return canvas;
    }

    function handlePointerMove(gd, state, evt) {
        if (evt.buttons !== 0 || !state.ready || !state.labelGrid) return;

        const dragLayer = gd.querySelector(".nsewdrag");
        if (!dragLayer) return;
        const r = dragLayer.getBoundingClientRect();
        if (
            r.width <= 0 ||
            r.height <= 0 ||
            evt.clientX < r.left ||
            evt.clientX > r.right ||
            evt.clientY < r.top ||
            evt.clientY > r.bottom
        ) {
            scheduleLeave(gd, state);
            return;
        }

        const xaxis = gd._fullLayout && gd._fullLayout.xaxis;
        const yaxis = gd._fullLayout && gd._fullLayout.yaxis;
        const x0 = xaxis && xaxis.range ? Number(xaxis.range[0]) : -0.5;
        const x1 = xaxis && xaxis.range ? Number(xaxis.range[1]) : state.width - 0.5;
        const y0 = yaxis && yaxis.range ? Number(yaxis.range[0]) : -0.5;
        const y1 = yaxis && yaxis.range ? Number(yaxis.range[1]) : state.height - 0.5;

        const dataX = x0 + ((evt.clientX - r.left) / r.width) * (x1 - x0);
        const dataY = y1 - ((evt.clientY - r.top) / r.height) * (y1 - y0);
        const col = Math.round(dataX);
        const row = state.height - 1 - Math.round(dataY);

        let lbl = 0;
        if (col >= 0 && col < state.width && row >= 0 && row < state.height) {
            lbl = state.labelGrid[row * state.width + col];
        }

        if (lbl <= 0) {
            scheduleLeave(gd, state);
            return;
        }

        clearTimer(state, "leaveTimer");
        clearTimer(state, "clearTimer");
        updateReadout(lbl, col, state.height - 1 - row, state);

        if (state.isDimmed) {
            if (lbl === state.activeLabel) {
                return;
            }
            // Already dimmed: switch to the new cell immediately without re-animating
            clearTimer(state, "dwellTimer");
            state.pendingLabel = lbl;
            const canvas = renderMaskPixels(gd, state, lbl);
            if (canvas) {
                canvas.style.opacity = "1";
                state.activeLabel = lbl;
            }
            return;
        }

        if (state.pendingLabel === lbl && state.dwellTimer !== null) {
            return;
        }

        clearTimer(state, "dwellTimer");
        state.pendingLabel = lbl;
        state.dwellTimer = window.setTimeout(() => {
            state.dwellTimer = null;
            if (state.pendingLabel !== lbl || state.isDimmed) return;
            const canvas = renderMaskPixels(gd, state, lbl);
            if (!canvas) return;
            canvas.style.transition = REDUCED_MOTION
                ? "none"
                : `opacity ${FADE_IN_MS}ms ease`;
            if (!REDUCED_MOTION) {
                void canvas.offsetWidth;
            }
            canvas.style.opacity = "1";
            state.isDimmed = true;
            state.activeLabel = lbl;
        }, REDUCED_MOTION ? 0 : HOVER_DWELL_MS);
    }

    function bindPlot(gd) {
        if (!gd || gd.__rpeHoverDimBound || typeof gd.on !== "function") return;
        gd.__rpeHoverDimBound = true;

        const state = {
            uri: null,
            ready: false,
            isDimmed: false,
            activeLabel: 0,
            pendingLabel: 0,
            dwellTimer: null,
            leaveTimer: null,
            clearTimer: null,
            metricLabel: "Value",
            cellValues: {},
            width: 0,
            height: 0,
            labelGrid: null,
            veilCanvas: null,
            veilCtx: null,
            veilImgData: null,
            veilBuf32: null,
        };

        const syncFromLayout = () => {
            const meta = gd.layout && gd.layout.meta;
            decodeLabelMap(state, meta);
            const canvas = ensureOverlayCanvas(gd);
            if (canvas) syncCanvasBounds(gd, canvas);
            fadeOutDimming(gd, state, true);
        };

        gd.on("plotly_afterplot", syncFromLayout);
        gd.on("plotly_relayout", () => fadeOutDimming(gd, state, true));
        gd.addEventListener("mousemove", (evt) => handlePointerMove(gd, state, evt));
        gd.addEventListener("mouseleave", () => fadeOutDimming(gd, state, false));

        syncFromLayout();
    }

    function scanAndBind() {
        const gd = document.querySelector(GRAPH_SELECTOR);
        if (gd) bindPlot(gd);
    }

    if (document.readyState === "loading") {
        document.addEventListener("DOMContentLoaded", scanAndBind);
    } else {
        scanAndBind();
    }

    const observer = new MutationObserver(scanAndBind);
    observer.observe(document.documentElement, { childList: true, subtree: true });
})();
