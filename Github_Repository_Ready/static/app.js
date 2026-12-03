(() => {
  const form = document.getElementById("evaluation-form");
  const mixture = document.getElementById("mixture");
  const mixtureName = document.getElementById("mixture-name");
  const mixturePreview = document.getElementById("mixture-preview");
  const mixtureAudio = document.getElementById("mixture-audio");
  const button = document.getElementById("run-button");
  const results = document.getElementById("results");
  const explainPanel = document.getElementById("explain-panel");
  const clientError = document.getElementById("client-error");
  const themeButtons = document.querySelectorAll("[data-theme-choice]");
  const themeStorageKey = "two-speaker-lab-theme";
  let mixturePreviewUrl = null;

  const applyTheme = (theme, persist = true) => {
    const selectedTheme = theme === "light" ? "light" : "dark";
    document.documentElement.dataset.theme = selectedTheme;
    themeButtons.forEach((themeButton) => {
      const isSelected = themeButton.dataset.themeChoice === selectedTheme;
      themeButton.setAttribute("aria-pressed", String(isSelected));
    });
    if (persist) {
      try {
        localStorage.setItem(themeStorageKey, selectedTheme);
      } catch (_error) {
        // The interface still works if the browser blocks local storage.
      }
    }
  };

  let storedTheme = "dark";
  try {
    storedTheme = localStorage.getItem(themeStorageKey) || "dark";
  } catch (_error) {
    // Keep the existing dark default when storage is unavailable.
  }
  applyTheme(storedTheme, false);
  themeButtons.forEach((themeButton) => {
    themeButton.addEventListener("click", () => applyTheme(themeButton.dataset.themeChoice));
  });

  const node = (tag, className, text) => {
    const element = document.createElement(tag);
    if (className) element.className = className;
    if (text !== undefined && text !== null) element.textContent = text;
    return element;
  };

  const appendText = (parent, tag, className, text) => {
    const element = node(tag, className, text);
    parent.append(element);
    return element;
  };

  const makeLink = (label, href, className = "") => {
    const link = node("a", className, label);
    link.href = href;
    return link;
  };

  const makeChip = (text, className = "") => node("span", className, text);

  const clear = (element) => {
    while (element.firstChild) element.removeChild(element.firstChild);
  };

  const showError = (message) => {
    clear(clientError);
    appendText(clientError, "strong", "", "Could not run the evaluation.");
    appendText(clientError, "span", "", message);
    clientError.hidden = false;
  };

  const hideError = () => {
    clear(clientError);
    clientError.hidden = true;
  };

  const setBusy = (busy) => {
    const controls = form.querySelectorAll("input, select, button");
    controls.forEach((control) => { control.disabled = busy; });
    if (busy) {
      button.querySelector("span").textContent = "Processing locally - keep this page open";
      button.querySelector("small").textContent = "Loading models and separating audio. This can take several minutes on CPU.";
    } else {
      button.querySelector("span").textContent = "Run selected comparison";
      button.querySelector("small").textContent = "CPU processing can take time for SepFormer and NASS";
    }
  };

  const renderMetric = (metrics) => {
    const metric = node("div", "metric-box");
    if (!metrics) {
      metric.classList.add("muted");
      appendText(metric, "span", "", "Objective metric unavailable");
      appendText(metric, "small", "", "Upload both clean references on the next run to calculate PI-SI-SDRi.");
      return metric;
    }
    appendText(metric, "span", "", "PI-SI-SDRi");
    appendText(metric, "strong", "", `${metrics.pi_si_sdri_db} dB`);
    appendText(metric, "small", "", `PI-SI-SDR: ${metrics.pi_si_sdr_db} dB - ${metrics.best_assignment}`);
    return metric;
  };

  const diagnosticValue = (value, suffix = "") => (
    value === null || value === undefined ? "N/A" : `${value}${suffix}`
  );

  const renderNoReferenceDiagnostics = (diagnostics) => {
    if (!diagnostics) return null;
    const box = node("div", "diagnostics-box");
    appendText(box, "span", "", "No-reference separation self-check");
    appendText(box, "small", "", "These are output diagnostics, not PI-SI-SDRi or ground-truth quality.");
    const values = node("div", "diagnostic-values");
    [
      ["Gain-aligned consistency", diagnosticValue(diagnostics.mixture_consistency_snr_db, " dB")],
      ["Output similarity", diagnosticValue(diagnostics.output_similarity_abs)],
      ["Energy difference", diagnosticValue(diagnostics.energy_difference_db, " dB")],
    ].forEach(([label, value]) => {
      const item = node("div");
      appendText(item, "small", "", label);
      appendText(item, "strong", "", value);
      values.append(item);
    });
    box.append(values);
    return box;
  };

  const renderOutputs = (outputs) => {
    const area = node("div", "audio-outputs");
    outputs.forEach((output) => {
      const item = node("div", "audio-output");
      const heading = node("div");
      appendText(heading, "strong", "", output.label);
      const download = makeLink("Download WAV", output.url);
      download.download = "";
      heading.append(download);
      const audio = document.createElement("audio");
      audio.controls = true;
      audio.preload = "metadata";
      audio.src = output.url;
      audio.textContent = "Your browser cannot play this audio file.";
      item.append(heading, audio);
      area.append(item);
    });
    return area;
  };

  const renderModel = (item) => {
    const article = node("article", "model-result");
    const topline = node("div", "result-topline");
    const name = node("div");
    appendText(name, "p", "", item.short);
    appendText(name, "h3", "", item.label);
    topline.append(name);
    if (!item.error) appendText(topline, "span", "", `${item.real_time_factor}x realtime`);
    article.append(topline);

    if (item.error) {
      article.classList.add("model-error");
      const error = node("div", "inline-error");
      appendText(error, "strong", "", "This model could not finish.");
      appendText(error, "span", "", item.error);
      const diagnostic = makeLink("Open diagnostic", item.error_log, "");
      diagnostic.target = "_blank";
      diagnostic.rel = "noopener";
      error.append(diagnostic);
      article.append(error);
      return article;
    }

    const timing = node("dl", "timing");
    [["Inference", `${item.inference_seconds} s`], ["Real-time factor", `${item.real_time_factor}x`]].forEach(([label, value]) => {
      const group = node("div");
      appendText(group, "dt", "", label);
      appendText(group, "dd", "", value);
      timing.append(group);
    });
    article.append(timing, renderMetric(item.metrics));
    if (!item.metrics) {
      const diagnostics = renderNoReferenceDiagnostics(item.diagnostics);
      if (diagnostics) article.append(diagnostics);
    }
    article.append(renderOutputs(item.outputs));
    if (item.nass_log_url) {
      const log = makeLink("Open NASS process log", item.nass_log_url, "minor-link");
      log.target = "_blank";
      log.rel = "noopener";
      article.append(log);
    }
    return article;
  };

  const renderScoreComparison = (data) => {
    const scoredModels = data.models.filter((item) => !item.error && item.metrics);
    const comparison = node("section", "score-comparison");
    const heading = node("div", "score-comparison-heading");
    const scoreGrid = node("div", "score-grid");
    if (!scoredModels.length) {
      const diagnosticModels = data.models.filter((item) => !item.error && item.diagnostics);
      if (!diagnosticModels.length) return null;
      appendText(heading, "div", "eyebrow", "No clean references supplied");
      appendText(heading, "h3", "", "No-reference self-check by model");
      comparison.append(heading);
      const note = node("p", "score-comparison-note", "Higher gain-aligned consistency means the two outputs add back closer to the input after one shared loudness adjustment. Lower output similarity suggests more distinct tracks. Neither value proves separation accuracy.");
      diagnosticModels.forEach((item) => {
        const scoreCard = node("article", "score-card diagnostic-card");
        appendText(scoreCard, "span", "", item.label);
        appendText(scoreCard, "strong", "", diagnosticValue(item.diagnostics.mixture_consistency_snr_db, " dB"));
        appendText(scoreCard, "small", "", `Consistency | similarity: ${diagnosticValue(item.diagnostics.output_similarity_abs)}`);
        scoreGrid.append(scoreCard);
      });
      comparison.append(note, scoreGrid);
      return comparison;
    }
    appendText(heading, "div", "eyebrow", "Objective comparison");
    appendText(heading, "h3", "", "Individual PI-SI-SDRi by model");
    comparison.append(heading);
    scoredModels.forEach((item) => {
      const scoreCard = node("article", "score-card");
      appendText(scoreCard, "span", "", item.label);
      appendText(scoreCard, "strong", "", `${item.metrics.pi_si_sdri_db} dB`);
      appendText(scoreCard, "small", "", "PI-SI-SDRi on this mixture");
      scoreGrid.append(scoreCard);
    });
    comparison.append(scoreGrid);
    return comparison;
  };

  const renderResults = (data) => {
    clear(results);
    const heading = node("div", "results-heading");
    const headingCopy = node("div");
    appendText(headingCopy, "p", "eyebrow", "Evaluation complete");
    appendText(headingCopy, "h2", "", "Listen, compare, then report carefully.");
    const report = makeLink("Open run report", data.report_url, "report-link");
    report.target = "_blank";
    report.rel = "noopener";
    heading.append(headingCopy, report);

    const meta = node("div", "run-meta");
    const jobChip = node("span");
    appendText(jobChip, "strong", "", data.job_id);
    jobChip.append(" local job");
    meta.append(jobChip);
    meta.append(makeChip(`${data.input_duration_seconds} s mixture`));
    meta.append(makeChip(`${data.input_sample_rate} Hz evaluation rate`));
    meta.append(makeChip(
      data.references_supplied ? "References supplied - objective scores shown" : "Listening-only run - upload both references to score",
      data.references_supplied ? "metric-chip" : "listen-chip",
    ));

    const grid = node("div", "results-grid");
    data.models.forEach((item) => grid.append(renderModel(item)));
    const warning = node("p", "report-warning", "These are your group's local results. Do not replace paper-reported values with these values, and do not call this one recording a final dataset result.");
    const comparison = renderScoreComparison(data);
    results.append(heading, meta);
    if (comparison) results.append(comparison);
    results.append(grid, warning);
    if (explainPanel) explainPanel.hidden = true;
    results.hidden = false;
    results.focus({ preventScroll: true });
  };

  if (mixture && mixtureName) {
    mixture.addEventListener("change", () => {
      const selectedFile = mixture.files && mixture.files[0];
      mixtureName.textContent = selectedFile
        ? `Selected: ${selectedFile.name}`
        : "No mixture selected yet";
      if (mixturePreviewUrl) {
        URL.revokeObjectURL(mixturePreviewUrl);
        mixturePreviewUrl = null;
      }
      if (!selectedFile || !mixturePreview || !mixtureAudio) {
        if (mixturePreview) mixturePreview.hidden = true;
        return;
      }
      mixturePreviewUrl = URL.createObjectURL(selectedFile);
      mixtureAudio.src = mixturePreviewUrl;
      mixturePreview.hidden = false;
    });
  }

  window.addEventListener("beforeunload", () => {
    if (mixturePreviewUrl) URL.revokeObjectURL(mixturePreviewUrl);
  });

  if (form && button && results && clientError) {
    form.addEventListener("submit", async (event) => {
      event.preventDefault();
      if (!form.reportValidity()) return;
      hideError();
      const payload = new FormData(form);
      setBusy(true);
      try {
        const response = await fetch(form.dataset.apiUrl, { method: "POST", body: payload });
        let data;
        try {
          data = await response.json();
        } catch (_error) {
          throw new Error("The local server returned an unreadable response. Restart the web interface and try again.");
        }
        if (!response.ok) throw new Error(data.error || "The local evaluation could not start.");
        renderResults(data);
      } catch (error) {
        showError(error instanceof Error ? error.message : "An unknown local error occurred.");
      } finally {
        setBusy(false);
      }
    });
  }
})();
