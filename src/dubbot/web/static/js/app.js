/**
 * Dubbot AI - Web Studio Frontend Logic
 * Manages video upload, language selection, SSE progress streaming,
 * synchronized video preview, and task history.
 */

document.addEventListener("DOMContentLoaded", () => {
    // State
    const state = {
        languages: [],
        selectedTargets: ["japonca"], // default target
        isMultiLang: false,
        inputMode: "upload", // "upload" or "sample"
        selectedFile: null,
        selectedSample: null,
        currentTaskId: null,
        eventSource: null,
        currentTaskData: null,
        activeOutputIndex: 0,
    };

    // DOM Elements
    const tabUploadBtn = document.getElementById("tabUploadBtn");
    const tabSampleBtn = document.getElementById("tabSampleBtn");
    const paneUpload = document.getElementById("paneUpload");
    const paneSample = document.getElementById("paneSample");
    
    const dropZone = document.getElementById("dropZone");
    const videoFileInput = document.getElementById("videoFileInput");
    const selectedFileCard = document.getElementById("selectedFileCard");
    const selectedFileName = document.getElementById("selectedFileName");
    const selectedFileSize = document.getElementById("selectedFileSize");
    const btnRemoveFile = document.getElementById("btnRemoveFile");
    
    const sampleGrid = document.getElementById("sampleGrid");
    const compactPreviewContainer = document.getElementById("compactPreviewContainer");
    const inputVideoPreview = document.getElementById("inputVideoPreview");
    const previewDurationBadge = document.getElementById("previewDurationBadge");

    const multiLangToggle = document.getElementById("multiLangToggle");
    const langSearchInput = document.getElementById("langSearchInput");
    const languageGrid = document.getElementById("languageGrid");
    const targetChips = document.getElementById("targetChips");

    const advancedToggle = document.getElementById("advancedToggle");
    const advancedBody = document.getElementById("advancedBody");
    const sourceLangSelect = document.getElementById("sourceLangSelect");
    const whisperModelSelect = document.getElementById("whisperModelSelect");
    const audioCodecSelect = document.getElementById("audioCodecSelect");
    const speakerWavInput = document.getElementById("speakerWavInput");

    const btnStartDubbing = document.getElementById("btnStartDubbing");
    
    // Result & Progress Elements
    const emptyStateCard = document.getElementById("emptyStateCard");
    const progressCard = document.getElementById("progressCard");
    const progressStatusText = document.getElementById("progressStatusText");
    const progressPercentBadge = document.getElementById("progressPercentBadge");
    const progressBarFill = document.getElementById("progressBarFill");
    
    const terminalToggle = document.getElementById("terminalToggle");
    const terminalBody = document.getElementById("terminalBody");
    const terminalOutput = document.getElementById("terminalOutput");
    
    const resultCard = document.getElementById("resultCard");
    const resultVideoTitle = document.getElementById("resultVideoTitle");
    const statElapsed = document.getElementById("statElapsed");
    const statSegments = document.getElementById("statSegments");
    const outputLangTabs = document.getElementById("outputLangTabs");
    const playerOriginal = document.getElementById("playerOriginal");
    const playerDubbed = document.getElementById("playerDubbed");
    const labelOrigLang = document.getElementById("labelOrigLang");
    const labelDubbedLang = document.getElementById("labelDubbedLang");
    const btnSyncPlay = document.getElementById("btnSyncPlay");
    const btnSyncSeekStart = document.getElementById("btnSyncSeekStart");
    const btnDownloadVideo = document.getElementById("btnDownloadVideo");
    const btnDownloadReport = document.getElementById("btnDownloadReport");
    const transcriptTableBody = document.getElementById("transcriptTableBody");

    const btnRefreshHistory = document.getElementById("btnRefreshHistory");
    const historyList = document.getElementById("historyList");

    // =========================================================================
    // 1. Initialization & Data Fetching
    // =========================================================================
    async function init() {
        await Promise.all([fetchLanguages(), fetchSamples(), fetchHistory()]);
        setupEventListeners();
    }

    async function fetchLanguages() {
        try {
            const res = await fetch("/api/languages");
            if (!res.ok) throw new Error("Diller yüklenemedi");
            state.languages = await res.json();
            renderLanguageGrid();
            renderTargetChips();
        } catch (err) {
            console.error("fetchLanguages error:", err);
        }
    }

    async function fetchSamples() {
        try {
            const res = await fetch("/api/samples");
            if (!res.ok) throw new Error("Örnekler yüklenemedi");
            const samples = await res.json();
            renderSampleGrid(samples);
        } catch (err) {
            console.error("fetchSamples error:", err);
            sampleGrid.innerHTML = `<div class="sample-loading">Örnek videolar listelenemedi.</div>`;
        }
    }

    async function fetchHistory() {
        try {
            const res = await fetch("/api/tasks");
            if (!res.ok) throw new Error("Geçmiş yüklenemedi");
            const tasks = await res.json();
            renderHistory(tasks);
        } catch (err) {
            console.error("fetchHistory error:", err);
        }
    }

    // =========================================================================
    // 2. Rendering UI Components
    // =========================================================================
    function renderLanguageGrid(filterQuery = "") {
        languageGrid.innerHTML = "";
        const query = filterQuery.toLowerCase().trim();

        const filtered = state.languages.filter(l => 
            l.name_tr.toLowerCase().includes(query) ||
            l.name_en.toLowerCase().includes(query) ||
            l.code.toLowerCase().includes(query) ||
            (l.alias && l.alias.toLowerCase().includes(query))
        );

        if (filtered.length === 0) {
            languageGrid.innerHTML = `<div style="grid-column: 1/-1; font-size: 0.8rem; color: var(--text-muted); padding: 12px; text-align: center;">Eşleşen dil bulunamadı.</div>`;
            return;
        }

        filtered.forEach(lang => {
            const isSelected = state.selectedTargets.includes(lang.alias) || state.selectedTargets.includes(lang.code);
            const card = document.createElement("div");
            card.className = `lang-card ${isSelected ? "active" : ""}`;
            card.dataset.code = lang.code;
            card.dataset.alias = lang.alias || lang.code;
            card.innerHTML = `
                <span class="lang-flag">${lang.flag}</span>
                <div class="lang-text">
                    <span class="lang-name-tr">${lang.name_tr}</span>
                    <span class="lang-code">${lang.code.toUpperCase()}</span>
                </div>
            `;
            card.addEventListener("click", () => toggleLanguageSelection(lang));
            languageGrid.appendChild(card);
        });
    }

    function renderTargetChips() {
        targetChips.innerHTML = "";
        if (state.selectedTargets.length === 0) {
            targetChips.innerHTML = `<span style="font-size: 0.75rem; color: var(--text-muted);">Lütfen bir dil seçin</span>`;
            return;
        }

        state.selectedTargets.forEach(targetKey => {
            const langObj = state.languages.find(l => l.alias === targetKey || l.code === targetKey);
            const label = langObj ? `${langObj.flag} ${langObj.name_tr}` : targetKey;
            
            const chip = document.createElement("span");
            chip.className = "target-chip";
            chip.innerHTML = `
                <span>${label}</span>
                <span class="chip-remove" title="Kaldır">&times;</span>
            `;
            chip.querySelector(".chip-remove").addEventListener("click", (e) => {
                e.stopPropagation();
                removeTargetLanguage(targetKey);
            });
            targetChips.appendChild(chip);
        });
    }

    function toggleLanguageSelection(lang) {
        const key = lang.alias || lang.code;
        if (!state.isMultiLang) {
            // Single selection mode
            state.selectedTargets = [key];
        } else {
            // Multi-selection mode
            const index = state.selectedTargets.indexOf(key);
            if (index >= 0) {
                if (state.selectedTargets.length > 1) {
                    state.selectedTargets.splice(index, 1);
                }
            } else {
                state.selectedTargets.push(key);
            }
        }
        renderLanguageGrid(langSearchInput.value);
        renderTargetChips();
    }

    function removeTargetLanguage(key) {
        if (state.selectedTargets.length <= 1) return; // Keep at least one
        state.selectedTargets = state.selectedTargets.filter(k => k !== key);
        renderLanguageGrid(langSearchInput.value);
        renderTargetChips();
    }

    function renderSampleGrid(samples) {
        sampleGrid.innerHTML = "";
        if (samples.length === 0) {
            sampleGrid.innerHTML = `<div class="sample-loading">Klasörde örnek video bulunamadı.</div>`;
            return;
        }

        samples.forEach(s => {
            const card = document.createElement("div");
            card.className = "sample-card";
            card.innerHTML = `
                <span class="sample-title">🎥 ${s.filename}</span>
                <span class="sample-size">${s.size_mb} MB</span>
            `;
            card.addEventListener("click", () => selectSample(s, card));
            sampleGrid.appendChild(card);
        });
    }

    function selectSample(sample, cardElement) {
        state.inputMode = "sample";
        state.selectedSample = sample;
        state.selectedFile = null;

        // Visual selection in sample grid
        document.querySelectorAll(".sample-card").forEach(c => c.classList.remove("active"));
        cardElement.classList.add("active");

        // Set up video preview
        inputVideoPreview.src = `/stream/sample/${encodeURIComponent(sample.filename)}`;
        compactPreviewContainer.style.display = "block";
        inputVideoPreview.onloadedmetadata = () => {
            const mins = Math.floor(inputVideoPreview.duration / 60);
            const secs = Math.floor(inputVideoPreview.duration % 60);
            previewDurationBadge.textContent = `${String(mins).padStart(2, "0")}:${String(secs).padStart(2, "0")}`;
        };
    }

    function renderHistory(tasks) {
        historyList.innerHTML = "";
        if (tasks.length === 0) {
            historyList.innerHTML = `<div class="history-empty">Henüz tamamlanan dublaj görevi yok.</div>`;
            return;
        }

        tasks.forEach(task => {
            const isSuccess = task.status === "completed";
            const dateStr = new Date(task.created_at * 1000).toLocaleTimeString("tr-TR", { hour: "2-digit", minute: "2-digit" });
            const item = document.createElement("div");
            item.className = "history-item";
            item.innerHTML = `
                <div class="history-info">
                    <span class="history-title">${task.input_filename} &rarr; ${task.target_langs.join(", ")}</span>
                    <span class="history-meta">${dateStr} &bull; ${task.status.toUpperCase()} &bull; ${task.elapsed_sec}s</span>
                </div>
                <div class="history-actions">
                    ${isSuccess && task.outputs.length > 0 ? `
                        <button class="btn-history-play" data-task-id="${task.task_id}">İzle & Oynat</button>
                        <a href="/download/${task.task_id}/video/0" class="btn-history-dl" download title="İndir">📥</a>
                    ` : `<span style="font-size:0.75rem; color:var(--error-color);">Başarısız</span>`}
                </div>
            `;

            const playBtn = item.querySelector(".btn-history-play");
            if (playBtn) {
                playBtn.addEventListener("click", () => loadTaskIntoStudio(task.task_id));
            }

            historyList.appendChild(item);
        });
    }

    // =========================================================================
    // 3. Event Listeners Setup
    // =========================================================================
    function setupEventListeners() {
        // Tab Switching
        tabUploadBtn.addEventListener("click", () => {
            tabUploadBtn.classList.add("active");
            tabSampleBtn.classList.remove("active");
            paneUpload.style.display = "block";
            paneSample.style.display = "none";
            state.inputMode = "upload";
            if (state.selectedFile) {
                inputVideoPreview.src = URL.createObjectURL(state.selectedFile);
                compactPreviewContainer.style.display = "block";
            } else {
                compactPreviewContainer.style.display = "none";
            }
        });

        tabSampleBtn.addEventListener("click", () => {
            tabSampleBtn.classList.add("active");
            tabUploadBtn.classList.remove("active");
            paneSample.style.display = "block";
            paneUpload.style.display = "none";
            state.inputMode = "sample";
            if (state.selectedSample) {
                inputVideoPreview.src = `/stream/sample/${encodeURIComponent(state.selectedSample.filename)}`;
                compactPreviewContainer.style.display = "block";
            } else {
                compactPreviewContainer.style.display = "none";
            }
        });

        // Drop Zone Handlers
        dropZone.addEventListener("click", () => videoFileInput.click());
        dropZone.addEventListener("dragover", (e) => {
            e.preventDefault();
            dropZone.classList.add("dragover");
        });
        dropZone.addEventListener("dragleave", () => dropZone.classList.remove("dragover"));
        dropZone.addEventListener("drop", (e) => {
            e.preventDefault();
            dropZone.classList.remove("dragover");
            if (e.dataTransfer.files.length > 0) {
                handleFileSelection(e.dataTransfer.files[0]);
            }
        });
        videoFileInput.addEventListener("change", (e) => {
            if (e.target.files.length > 0) {
                handleFileSelection(e.target.files[0]);
            }
        });

        btnRemoveFile.addEventListener("click", (e) => {
            e.stopPropagation();
            clearSelectedFile();
        });

        // Search & Multi-Lang Toggle
        langSearchInput.addEventListener("input", (e) => renderLanguageGrid(e.target.value));
        multiLangToggle.addEventListener("change", (e) => {
            state.isMultiLang = e.target.checked;
            if (!state.isMultiLang && state.selectedTargets.length > 1) {
                state.selectedTargets = [state.selectedTargets[0]];
                renderLanguageGrid(langSearchInput.value);
                renderTargetChips();
            }
        });

        // Collapsible Advanced
        advancedToggle.addEventListener("click", () => {
            const isHidden = advancedBody.style.display === "none";
            advancedBody.style.display = isHidden ? "block" : "none";
            advancedToggle.querySelector(".collapse-icon").classList.toggle("rotated", isHidden);
        });

        terminalToggle.addEventListener("click", () => {
            const isHidden = terminalBody.style.display === "none";
            terminalBody.style.display = isHidden ? "block" : "none";
            terminalToggle.querySelector(".terminal-arrow").textContent = isHidden ? "▲" : "▼";
        });

        btnRefreshHistory.addEventListener("click", fetchHistory);

        // Synchronized Playback Handlers
        btnSyncPlay.addEventListener("click", toggleSyncPlayback);
        btnSyncSeekStart.addEventListener("click", () => {
            playerOriginal.currentTime = 0;
            playerDubbed.currentTime = 0;
        });

        // Start Dubbing
        btnStartDubbing.addEventListener("click", submitDubbingJob);
    }

    // =========================================================================
    // 4. File Selection & Clear
    // =========================================================================
    function handleFileSelection(file) {
        state.inputMode = "upload";
        state.selectedFile = file;
        state.selectedSample = null;

        selectedFileName.textContent = file.name;
        selectedFileSize.textContent = `${(file.size / (1024 * 1024)).toFixed(1)} MB`;
        selectedFileCard.style.display = "flex";
        dropZone.style.display = "none";

        // Preview video locally
        const blobUrl = URL.createObjectURL(file);
        inputVideoPreview.src = blobUrl;
        compactPreviewContainer.style.display = "block";
        inputVideoPreview.onloadedmetadata = () => {
            const mins = Math.floor(inputVideoPreview.duration / 60);
            const secs = Math.floor(inputVideoPreview.duration % 60);
            previewDurationBadge.textContent = `${String(mins).padStart(2, "0")}:${String(secs).padStart(2, "0")}`;
        };
    }

    function clearSelectedFile() {
        state.selectedFile = null;
        videoFileInput.value = "";
        selectedFileCard.style.display = "none";
        dropZone.style.display = "block";
        compactPreviewContainer.style.display = "none";
        inputVideoPreview.src = "";
    }

    // =========================================================================
    // 5. Job Submission & SSE Streaming
    // =========================================================================
    async function submitDubbingJob() {
        if (state.inputMode === "upload" && !state.selectedFile) {
            alert("Lütfen önce bir video dosyası yükleyin.");
            return;
        }
        if (state.inputMode === "sample" && !state.selectedSample) {
            alert("Lütfen bir hazır örnek video seçin.");
            return;
        }
        if (state.selectedTargets.length === 0) {
            alert("Lütfen en az bir hedef dil seçin.");
            return;
        }

        // Set Loading State
        setSubmittingUI(true);

        try {
            let res;
            if (state.inputMode === "upload") {
                const formData = new FormData();
                formData.append("video", state.selectedFile);
                formData.append("target_langs", state.selectedTargets.join(","));
                formData.append("source_lang", sourceLangSelect.value);
                formData.append("whisper_model", whisperModelSelect.value);
                formData.append("audio_codec", audioCodecSelect.value);
                if (speakerWavInput.files.length > 0) {
                    formData.append("speaker_wav", speakerWavInput.files[0]);
                }
                res = await fetch("/api/dub", { method: "POST", body: formData });
            } else {
                const payload = {
                    sample_name: state.selectedSample.filename,
                    target_langs: state.selectedTargets.join(","),
                    source_lang: sourceLangSelect.value,
                    whisper_model: whisperModelSelect.value,
                    audio_codec: audioCodecSelect.value,
                };
                res = await fetch("/api/dub_sample", {
                    method: "POST",
                    headers: { "Content-Type": "application/json" },
                    body: JSON.stringify(payload),
                });
            }

            if (!res.ok) {
                const errData = await res.json().catch(() => ({}));
                throw new Error(errData.error || "Dublaj görevi başlatılamadı.");
            }

            const data = await res.json();
            state.currentTaskId = data.task_id;

            // Show progress view
            emptyStateCard.style.display = "none";
            resultCard.style.display = "none";
            progressCard.style.display = "block";
            resetStepper();

            // Connect SSE Stream
            connectTaskStream(data.task_id);

        } catch (err) {
            console.error("Submission error:", err);
            alert(`Hata: ${err.message}`);
            setSubmittingUI(false);
        }
    }

    function setSubmittingUI(isSubmitting) {
        btnStartDubbing.disabled = isSubmitting;
        const spinner = btnStartDubbing.querySelector(".btn-spinner");
        const icon = btnStartDubbing.querySelector(".btn-icon");
        const text = btnStartDubbing.querySelector(".btn-text");

        if (isSubmitting) {
            spinner.style.display = "inline-block";
            icon.style.display = "none";
            text.textContent = "Dublaj İşleniyor...";
        } else {
            spinner.style.display = "none";
            icon.style.display = "inline-block";
            text.textContent = "Yapay Zeka Dublajını Başlat";
        }
    }

    function resetStepper() {
        for (let i = 1; i <= 6; i++) {
            const node = document.getElementById(`stepNode${i}`);
            node.classList.remove("active", "completed");
        }
        progressBarFill.style.width = "0%";
        progressPercentBadge.textContent = "0%";
        progressStatusText.textContent = "Hazırlanıyor...";
        terminalOutput.textContent = "Dublaj görevi başlatıldı...\n";
    }

    function connectTaskStream(taskId) {
        if (state.eventSource) {
            state.eventSource.close();
        }

        const sse = new EventSource(`/api/task/${taskId}/events`);
        state.eventSource = sse;

        sse.onmessage = (event) => {
            try {
                const task = JSON.parse(event.data);
                updateProgressUI(task);

                if (task.status === "completed") {
                    sse.close();
                    setSubmittingUI(false);
                    setTimeout(() => showResultStudio(task), 600);
                    fetchHistory();
                } else if (task.status === "failed") {
                    sse.close();
                    setSubmittingUI(false);
                    alert(`Dublaj başarısız oldu: ${task.error}`);
                    fetchHistory();
                }
            } catch (e) {
                console.error("SSE parse error:", e);
            }
        };

        sse.onerror = () => {
            // Fallback to polling if SSE is disconnected
            console.warn("SSE disconnected, polling task status...");
            sse.close();
            startPollingTask(taskId);
        };
    }

    function startPollingTask(taskId) {
        const interval = setInterval(async () => {
            try {
                const res = await fetch(`/api/task/${taskId}`);
                if (!res.ok) return;
                const task = await res.json();
                updateProgressUI(task);

                if (task.status === "completed") {
                    clearInterval(interval);
                    setSubmittingUI(false);
                    showResultStudio(task);
                    fetchHistory();
                } else if (task.status === "failed") {
                    clearInterval(interval);
                    setSubmittingUI(false);
                    alert(`Dublaj başarısız oldu: ${task.error}`);
                    fetchHistory();
                }
            } catch (err) {
                console.error("Polling error:", err);
            }
        }, 1500);
    }

    function updateProgressUI(task) {
        const pct = task.progress_percent || 0;
        progressBarFill.style.width = `${pct}%`;
        progressPercentBadge.textContent = `${pct}%`;
        progressStatusText.textContent = task.stage_message || "İşleniyor...";

        // Update Stepper
        const currentStage = task.stage || 0;
        for (let i = 1; i <= 6; i++) {
            const node = document.getElementById(`stepNode${i}`);
            if (i < currentStage) {
                node.classList.remove("active");
                node.classList.add("completed");
            } else if (i === currentStage) {
                node.classList.add("active");
                node.classList.remove("completed");
            } else {
                node.classList.remove("active", "completed");
            }
        }

        // Update Terminal Logs
        if (task.logs && task.logs.length > 0) {
            terminalOutput.textContent = task.logs.join("\n");
            terminalBody.scrollTop = terminalBody.scrollHeight;
        }
    }

    // =========================================================================
    // 6. Result & Video Comparison Studio
    // =========================================================================
    function showResultStudio(task) {
        state.currentTaskData = task;
        state.activeOutputIndex = 0;

        progressCard.style.display = "none";
        resultCard.style.display = "block";

        resultVideoTitle.textContent = `${task.input_filename} - Dublaj Tamamlandı`;
        statElapsed.textContent = `⏱️ ${task.elapsed_sec}s`;

        // Render Output Language Tabs (if multiple languages)
        outputLangTabs.innerHTML = "";
        if (task.outputs && task.outputs.length > 1) {
            outputLangTabs.style.display = "flex";
            task.outputs.forEach((out, idx) => {
                const tab = document.createElement("button");
                tab.className = `out-tab-btn ${idx === 0 ? "active" : ""}`;
                tab.textContent = out.target_lang.toUpperCase();
                tab.addEventListener("click", () => switchOutputTab(idx));
                outputLangTabs.appendChild(tab);
            });
        } else {
            outputLangTabs.style.display = "none";
        }

        // Set video players
        playerOriginal.src = `/stream/video/${task.task_id}/original`;
        labelOrigLang.textContent = (task.source_lang && task.source_lang !== "auto") ? task.source_lang.toUpperCase() : "Orijinal";

        loadOutputToPlayer(0);
    }

    function switchOutputTab(index) {
        state.activeOutputIndex = index;
        document.querySelectorAll(".out-tab-btn").forEach((btn, idx) => {
            btn.classList.toggle("active", idx === index);
        });
        loadOutputToPlayer(index);
    }

    function loadOutputToPlayer(index) {
        const task = state.currentTaskData;
        if (!task || !task.outputs || !task.outputs[index]) return;

        const out = task.outputs[index];
        playerDubbed.src = `/stream/video/${task.task_id}/dubbed/${index}`;
        labelDubbedLang.textContent = out.target_lang.toUpperCase();
        statSegments.textContent = `🗣️ ${out.segments_count || (out.segments ? out.segments.length : 0)} Parça`;

        // Download Links
        btnDownloadVideo.href = `/download/${task.task_id}/video/${index}`;
        btnDownloadVideo.setAttribute("download", out.output_filename);

        btnDownloadReport.href = `/download/${task.task_id}/report/${index}`;
        btnDownloadReport.setAttribute("download", `${out.output_filename.replace(/\.mp4$/i, "")}_report.json`);

        // Render Transcripts Table
        renderTranscriptTable(out.segments || []);
    }

    function renderTranscriptTable(segments) {
        transcriptTableBody.innerHTML = "";
        if (!segments || segments.length === 0) {
            transcriptTableBody.innerHTML = `<tr><td colspan="3" style="text-align:center; color:var(--text-muted);">Diyalog parçası kaydedilmedi.</td></tr>`;
            return;
        }

        segments.forEach(seg => {
            const tr = document.createElement("tr");
            const startStr = `${seg.start.toFixed(2)}s`;
            const endStr = `${seg.end.toFixed(2)}s`;
            tr.innerHTML = `
                <td class="time-stamp">${startStr} &rarr; ${endStr}</td>
                <td>${seg.original_text || seg.text || "-"}</td>
                <td style="color: #a5b4fc; font-weight: 500;">${seg.text || "-"}</td>
            `;
            // Clicking a row seeks the video to that time!
            tr.style.cursor = "pointer";
            tr.addEventListener("click", () => {
                playerOriginal.currentTime = seg.start;
                playerDubbed.currentTime = seg.start;
            });
            transcriptTableBody.appendChild(tr);
        });
    }

    function toggleSyncPlayback() {
        if (playerDubbed.paused) {
            // Align dubbed to original if close
            playerOriginal.play();
            playerDubbed.play();
            btnSyncPlay.querySelector(".icon").textContent = "⏸️";
        } else {
            playerOriginal.pause();
            playerDubbed.pause();
            btnSyncPlay.querySelector(".icon").textContent = "⏯️";
        }
    }

    async function loadTaskIntoStudio(taskId) {
        try {
            const res = await fetch(`/api/task/${taskId}`);
            if (!res.ok) throw new Error("Görev verisi alınamadı");
            const task = await res.json();
            emptyStateCard.style.display = "none";
            progressCard.style.display = "none";
            showResultStudio(task);
            window.scrollTo({ top: resultCard.offsetTop - 80, behavior: "smooth" });
        } catch (err) {
            alert(`Hata: ${err.message}`);
        }
    }

    // Start App
    init();
});
